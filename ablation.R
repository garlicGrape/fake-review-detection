# Does each feature block actually earn its place? Hold the classifier fixed and
# vary only the representation, on the identical split.
suppressPackageStartupMessages({
  library(text2vec); library(caret); library(dplyr); library(stringr)
  library(pROC); library(Matrix); library(glmnet); library(nnet)
})
try(lgr::get_logger("text2vec")$set_threshold("warn"), silent = TRUE)
set.seed(42)

df <- read.csv("deceptive-opinion.csv", stringsAsFactors = FALSE) %>%
  transmute(text = str_squish(text),
            label = factor(deceptive, levels = c("deceptive","truthful"))) %>%
  filter(!is.na(text), nchar(text) > 0)

# identical split to the main script (same seed, same first RNG draw)
train_idx <- createDataPartition(df$label, p = 0.8, list = FALSE)[, 1]
y_train <- df$label[train_idx]; y_test <- df$label[-train_idx]

# verify the split really is the one the main run used
chk <- read.csv("outputs/test_predictions.csv", stringsAsFactors = FALSE)
stopifnot(identical(as.character(y_test), as.character(chk$true_label)))
cat("split verified against test_predictions.csv\n")

fm <- readRDS("outputs/feature_matrices.rds")
Xtr <- fm$train; Xte <- fm$test
gl <- grep("^glove_", colnames(Xtr)); ls_ <- grep("^lsa_", colnames(Xtr))
st <- grep("^st_", colnames(Xtr))

# ---- the "old way": raw TF-IDF bag of words, fit on train only ---------------
prep_fun <- function(x) tolower(gsub("[^a-z' ]", " ", tolower(x)))
tr_txt <- df$text[train_idx]; te_txt <- df$text[-train_idx]
v <- create_vocabulary(itoken(tr_txt, prep_fun, word_tokenizer, progressbar = FALSE),
                       ngram = c(1L, 2L))
v <- prune_vocabulary(v, term_count_min = 3L, doc_proportion_max = 0.6)
vz <- vocab_vectorizer(v)
dtr <- create_dtm(itoken(tr_txt, prep_fun, word_tokenizer, progressbar = FALSE), vz)
dte <- create_dtm(itoken(te_txt, prep_fun, word_tokenizer, progressbar = FALSE), vz)
tf <- TfIdf$new(norm = "l2", sublinear_tf = TRUE)
BOW_tr <- fit_transform(dtr, tf); BOW_te <- transform(dte, tf)
cat(sprintf("bag-of-words dims: %d terms\n", ncol(BOW_tr)))

ctrl <- trainControl(method = "cv", number = 5, classProbs = TRUE,
                     summaryFunction = twoClassSummary, allowParallel = FALSE)

score <- function(name, Atr, Ate, dense = TRUE) {
  set.seed(42)
  if (dense) {
    m <- train(x = as.data.frame(Atr), y = y_train, method = "glmnet",
               metric = "ROC", trControl = ctrl, preProc = c("center","scale"),
               tuneLength = 8)
    pr <- predict(m, as.data.frame(Ate), type = "prob")$deceptive
  } else {
    cvfit <- cv.glmnet(Atr, y_train, family = "binomial", alpha = 0.5, nfolds = 5,
                       type.measure = "auc")
    pr <- as.numeric(predict(cvfit, Ate, s = "lambda.min", type = "response"))
    pr <- 1 - pr  # glmnet models P(second level = truthful)
  }
  cls <- factor(ifelse(pr > .5, "deceptive", "truthful"), levels = levels(y_train))
  cm <- confusionMatrix(cls, y_test, positive = "deceptive")
  ro <- roc(y_test, pr, levels = c("truthful","deceptive"), direction = "<", quiet = TRUE)
  data.frame(Representation = name, n_features = ncol(Atr),
             Accuracy = unname(cm$overall["Accuracy"]),
             AUC = as.numeric(auc(ro)))
}

res <- bind_rows(
  score("Bag-of-words TF-IDF (the old way)", BOW_tr, BOW_te, dense = FALSE),
  score("GloVe embeddings only",             Xtr[, gl],        Xte[, gl]),
  score("Stylometric only",                  Xtr[, st],        Xte[, st]),
  score("LSA only",                          Xtr[, ls_],       Xte[, ls_]),
  score("LSA + stylometric",                 Xtr[, c(ls_, st)], Xte[, c(ls_, st)]),
  score("LSA + GloVe",                       Xtr[, c(ls_, gl)], Xte[, c(ls_, gl)]),
  score("Full (GloVe + LSA + style)",        Xtr,              Xte)
)
cat("\n=== Same classifier (elastic-net), only the representation changes ===\n")
print(res %>% arrange(desc(Accuracy)), row.names = FALSE)

# ---- repeat the key contrasts with the neural network -----------------------
nn <- function(name, Atr, Ate) {
  set.seed(42)
  m <- train(x = as.data.frame(Atr), y = y_train, method = "nnet", metric = "ROC",
             trControl = ctrl, tuneGrid = expand.grid(size = 10, decay = 1),
             preProc = c("center","scale"), trace = FALSE, maxit = 200, MaxNWts = 60000)
  pr <- predict(m, as.data.frame(Ate), type = "prob")$deceptive
  cls <- predict(m, as.data.frame(Ate))
  cm <- confusionMatrix(cls, y_test, positive = "deceptive")
  ro <- roc(y_test, pr, levels = c("truthful","deceptive"), direction = "<", quiet = TRUE)
  data.frame(Representation = name, n_features = ncol(Atr),
             Accuracy = unname(cm$overall["Accuracy"]), AUC = as.numeric(auc(ro)))
}
res2 <- bind_rows(
  nn("LSA only",                   Xtr[, ls_],        Xte[, ls_]),
  nn("GloVe only",                 Xtr[, gl],         Xte[, gl]),
  nn("LSA + GloVe",                Xtr[, c(ls_, gl)], Xte[, c(ls_, gl)]),
  nn("Full (GloVe + LSA + style)", Xtr,               Xte)
)
cat("\n=== Same neural network (size 10, decay 1), only the representation changes ===\n")
print(res2 %>% arrange(desc(Accuracy)), row.names = FALSE)

write.csv(res,  "outputs/ablation_glmnet.csv", row.names = FALSE)
write.csv(res2, "outputs/ablation_nnet.csv",   row.names = FALSE)
