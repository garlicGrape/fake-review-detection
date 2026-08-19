# ==============================================================================
# Package the winning model into ONE self-contained file that can score raw text.
# A caret model object alone is not enough: it expects 180 LSA numbers, so the
# vocabulary, the IDF weights and the SVD basis have to travel with it.
# ==============================================================================
suppressPackageStartupMessages({
  library(text2vec); library(caret); library(dplyr); library(stringr)
  library(pROC); library(nnet); library(Matrix)
})
try(lgr::get_logger("text2vec")$set_threshold("warn"), silent = TRUE)
set.seed(42)

df <- read.csv("deceptive-opinion.csv", stringsAsFactors = FALSE) %>%
  transmute(text = str_squish(text),
            label = factor(deceptive, levels = c("deceptive","truthful"))) %>%
  filter(!is.na(text), nchar(text) > 0)
train_idx <- createDataPartition(df$label, p = 0.8, list = FALSE)[, 1]
tr_txt <- df$text[train_idx];  y_train <- df$label[train_idx]
te_txt <- df$text[-train_idx]; y_test  <- df$label[-train_idx]

prep_fun <- function(x) tolower(gsub("[^a-z' ]", " ", tolower(x)))

# --- fit the text pipeline on the training split, and KEEP the fitted objects --
vocab <- create_vocabulary(itoken(tr_txt, prep_fun, word_tokenizer, progressbar = FALSE),
                           ngram = c(1L, 2L))
vocab <- prune_vocabulary(vocab, term_count_min = 3L, doc_proportion_max = 0.6)
vectorizer <- vocab_vectorizer(vocab)
dtm_tr <- create_dtm(itoken(tr_txt, prep_fun, word_tokenizer, progressbar = FALSE), vectorizer)
tfidf  <- TfIdf$new(norm = "l2", sublinear_tf = TRUE)
dtm_tr_w <- fit_transform(dtm_tr, tfidf)
lsa <- LatentSemanticAnalysis$new(n_topics = 180L)
Ltr <- as.matrix(fit_transform(dtm_tr_w, lsa))
colnames(Ltr) <- paste0("lsa_", seq_len(ncol(Ltr)))

# The featuriser is a closure so the fitted vocabulary, IDF weights and SVD
# basis travel inside the saved object rather than having to be rebuilt.
make_featuriser <- function(vectorizer, tfidf, lsa) {
  pf <- function(x) tolower(gsub("[^a-z' ]", " ", tolower(x)))
  function(texts) {
    it <- itoken(as.character(texts), pf, word_tokenizer, progressbar = FALSE)
    d  <- create_dtm(it, vectorizer)
    m  <- as.matrix(transform(transform(d, tfidf), lsa))
    colnames(m) <- paste0("lsa_", seq_len(ncol(m)))
    as.data.frame(m)
  }
}
featurise <- make_featuriser(vectorizer, tfidf, lsa)

# --- retrain the winning configuration on these (consistent) features ---------
best <- readRDS("outputs/_cache_lsa_avnnet.rds")$bestTune
cat("winning configuration:\n"); print(best)
set.seed(42)
model <- train(x = as.data.frame(Ltr), y = y_train, method = "avNNet",
               trControl = trainControl(method = "none", classProbs = TRUE),
               tuneGrid = best, preProc = c("center","scale"),
               repeats = 5, trace = FALSE, maxit = 200, MaxNWts = 60000)

# --- verify on the held-out split before shipping ----------------------------
Xte <- featurise(te_txt)
pr  <- predict(model, Xte, type = "prob")$deceptive
cl  <- predict(model, Xte)
cm  <- confusionMatrix(cl, y_test, positive = "deceptive")
ro  <- roc(y_test, pr, levels = c("truthful","deceptive"), direction = "<", quiet = TRUE)
cat(sprintf("\nPackaged model on held-out test set: accuracy %.4f | AUC %.4f\n",
            cm$overall["Accuracy"], as.numeric(auc(ro))))

detector <- list(
  model = model, vectorizer = vectorizer, tfidf = tfidf, lsa = lsa,
  featurise = featurise, classes = levels(y_train),
  test_accuracy = unname(cm$overall["Accuracy"]), test_auc = as.numeric(auc(ro)),
  trained_on = "Ott et al. deceptive-opinion corpus, 1280 training reviews",
  built = Sys.time()
)
saveRDS(detector, "fake_review_detector.rds")
cat(sprintf("\nSaved fake_review_detector.rds (%.1f MB)\n",
            file.size("fake_review_detector.rds")/1048576))

# --- smoke-test the shipped artefact exactly as a user would ------------------
d <- readRDS("fake_review_detector.rds")
demo <- c(
  "My husband and I stayed at this luxurious hotel for our anniversary and the experience was absolutely amazing. The staff treated us like royalty and we will definitely recommend it to everyone!",
  "Room 1207 faced the alley so it was noisy until about 2am. Bathroom fan rattled. $189/night in March, which felt steep given the carpet stains, but the Michigan Ave location saved us cab fare."
)
probs <- predict(d$model, d$featurise(demo), type = "prob")
for (i in seq_along(demo)) {
  cat(sprintf("\n[%d] P(deceptive) = %.3f  -> %s\n     %s...\n", i, probs$deceptive[i],
              ifelse(probs$deceptive[i] > .5, "DECEPTIVE", "TRUTHFUL"), substr(demo[i], 1, 70)))
}
