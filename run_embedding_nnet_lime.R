# ==============================================================================
# Detecting Fake (Deceptive) Hotel Reviews  --  Neural Network + LIME
# ------------------------------------------------------------------------------
# Pipeline
#   1. Load & audit the deceptive-opinion corpus
#   2. Stratified 80/20 train/test split  (split FIRST -> no leakage)
#   3. Text representation, all fit on TRAIN only:
#        A. GloVe word vectors trained on the training corpus
#           -> TF-IDF weighted document embeddings
#        B. LSA (truncated SVD) of a TF-IDF uni+bigram DTM
#        C. Hand-built stylometric features from the deception literature
#   4. Neural network (nnet) tuned by repeated k-fold CV on ROC
#   5. Baselines (elastic-net logistic, random forest) for context
#   6. Full evaluation + visualisation suite
#   7. LIME explanations on raw text (semantic, word-level)
# ==============================================================================

required_pkgs <- c("text2vec","caret","glmnet","nnet","NeuralNetTools","lime",
                   "dplyr","stringr","ggplot2","pROC","tidyr","irlba","Matrix",
                   "ranger","viridis","patchwork","htmlwidgets","forcats",
                   "reshape2","scales","doParallel","foreach","wordcloud",
                   "RColorBrewer","tibble")
for (p in required_pkgs) {
  if (!requireNamespace(p, quietly = TRUE))
    install.packages(p, repos = "https://cloud.r-project.org")
}
suppressPackageStartupMessages({
  library(text2vec); library(caret); library(nnet); library(NeuralNetTools)
  library(lime); library(dplyr); library(stringr); library(ggplot2)
  library(pROC); library(tidyr); library(irlba); library(Matrix)
  library(ranger); library(viridis); library(patchwork); library(forcats)
  library(reshape2); library(scales); library(doParallel); library(foreach)
  library(wordcloud); library(RColorBrewer); library(tibble); library(glmnet)
})

set.seed(42)
# text2vec logs every ALS iteration at INFO level; quieten it
try(lgr::get_logger("text2vec")$set_threshold("warn"), silent = TRUE)

OUT <- "outputs"
dir.create(OUT, showWarnings = FALSE)
op <- function(f) file.path(OUT, f)

theme_set(theme_minimal(base_size = 12) +
          theme(plot.title    = element_text(face = "bold", size = 14),
                plot.subtitle = element_text(colour = "grey35"),
                panel.grid.minor = element_blank()))
PAL <- c(deceptive = "#D1495B", truthful = "#2E86AB")

log_step <- function(...) cat("\n=== ", sprintf(...), " ===\n", sep = "")

# Model fits are the expensive part of this script. Cache each one so an
# interrupted run resumes from where it stopped instead of starting over.
# Delete outputs/_cache_*.rds to force a clean retrain.
fit_or_load <- function(name, expr) {
  f <- op(paste0("_cache_", name, ".rds"))
  if (file.exists(f)) {
    cat(sprintf("[cache] reusing %s\n", name)); return(readRDS(f))
  }
  t0 <- Sys.time()
  m  <- force(expr)
  saveRDS(m, f)
  cat(sprintf("[fit] %s took %.1f min\n", name,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  m
}

# ------------------------------------------------------------------ 1. DATA ---
log_step("1. Loading data")
data_path <- "deceptive-opinion.csv"
df_raw <- read.csv(data_path, stringsAsFactors = FALSE)
stopifnot(all(c("text","deceptive") %in% colnames(df_raw)))

df <- df_raw %>%
  transmute(text  = str_squish(text),
            label = factor(deceptive, levels = c("deceptive","truthful")),
            polarity = df_raw$polarity,
            source   = df_raw$source,
            hotel    = df_raw$hotel) %>%
  filter(!is.na(text), nchar(text) > 0)

cat(sprintf("Rows: %d | Deceptive: %d | Truthful: %d\n",
            nrow(df), sum(df$label == "deceptive"), sum(df$label == "truthful")))
print(table(df$label, df$polarity))

# ---- 1a. Corpus overview plot
p_overview <-
  (ggplot(df, aes(label, fill = label)) +
     geom_bar(width = .6) +
     geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.4, size = 4) +
     scale_fill_manual(values = PAL, guide = "none") +
     labs(title = "Class balance", x = NULL, y = "Reviews") +
     expand_limits(y = max(table(df$label)) * 1.12)) +
  (df %>% mutate(nw = str_count(text, "\\S+")) %>%
     ggplot(aes(nw, fill = label)) +
     geom_density(alpha = .45, colour = NA) +
     scale_fill_manual(values = PAL) +
     labs(title = "Review length distribution", x = "Words per review",
          y = "Density", fill = NULL) +
     theme(legend.position = "top")) +
  (df %>% count(label, polarity) %>%
     ggplot(aes(polarity, n, fill = label)) +
     geom_col(position = "dodge", width = .7) +
     scale_fill_manual(values = PAL) +
     labs(title = "Design of the corpus", subtitle = "400 reviews per cell",
          x = NULL, y = "Reviews", fill = NULL) +
     theme(legend.position = "top"))
p_overview <- p_overview + plot_annotation(
  title = "Corpus overview - Ott et al. deceptive opinion spam",
  theme = theme(plot.title = element_text(face = "bold", size = 16)))
ggsave(op("01_corpus_overview.png"), p_overview, width = 14, height = 4.6, dpi = 150)

# ------------------------------------------------- 2. TRAIN / TEST SPLIT ------
log_step("2. Stratified 80/20 split")
train_idx   <- createDataPartition(df$label, p = 0.8, list = FALSE)[, 1]
train_texts <- df$text[train_idx];  y_train <- df$label[train_idx]
test_texts  <- df$text[-train_idx]; y_test  <- df$label[-train_idx]
cat(sprintf("Train %d | Test %d\n", length(train_texts), length(test_texts)))

# ------------------------------------------- 3. TEXT REPRESENTATION -----------
prep_fun <- function(x) tolower(gsub("[^a-z' ]", " ", tolower(x)))
tok_fun  <- word_tokenizer

log_step("3a. Vocabulary + TF-IDF (uni + bigrams), fit on TRAIN only")
it_train <- itoken(train_texts, preprocessor = prep_fun, tokenizer = tok_fun,
                   progressbar = FALSE)
vocab <- create_vocabulary(it_train, ngram = c(1L, 2L),
                           stopwords = character(0))
vocab <- prune_vocabulary(vocab, term_count_min = 3L, doc_proportion_max = 0.6)
cat(sprintf("Vocabulary terms retained: %d\n", nrow(vocab)))
vectorizer <- vocab_vectorizer(vocab)

dtm_train  <- create_dtm(itoken(train_texts, prep_fun, tok_fun, progressbar = FALSE),
                         vectorizer)
tfidf      <- TfIdf$new(norm = "l2", sublinear_tf = TRUE)
dtm_train_tfidf <- fit_transform(dtm_train, tfidf)

log_step("3b. GloVe word vectors trained on the TRAINING corpus")
vocab_uni <- create_vocabulary(itoken(train_texts, prep_fun, tok_fun, progressbar = FALSE),
                               ngram = c(1L, 1L))
vocab_uni <- prune_vocabulary(vocab_uni, term_count_min = 3L)
vec_uni   <- vocab_vectorizer(vocab_uni)
tcm <- create_tcm(itoken(train_texts, prep_fun, tok_fun, progressbar = FALSE),
                  vec_uni, skip_grams_window = 8L)

GLOVE_DIM   <- 100L
glove       <- GlobalVectors$new(rank = GLOVE_DIM, x_max = 10)
w_main      <- glove$fit_transform(tcm, n_iter = 60, convergence_tol = 1e-4,
                                   n_threads = max(1, parallel::detectCores() - 1))
word_vectors <- w_main + t(glove$components)
rm(tcm, w_main); invisible(gc())
cat(sprintf("GloVe matrix: %d words x %d dims\n", nrow(word_vectors), ncol(word_vectors)))

# TF-IDF weighted document embedding built from a unigram TF-IDF DTM
dtm_uni_train <- create_dtm(itoken(train_texts, prep_fun, tok_fun, progressbar = FALSE),
                            vec_uni)
tfidf_uni     <- TfIdf$new(norm = "none", sublinear_tf = TRUE)
invisible(fit_transform(dtm_uni_train, tfidf_uni))

glove_aligned <- word_vectors[colnames(dtm_uni_train), , drop = FALSE]

doc_embed <- function(dtm_uni_weighted) {
  num <- as.matrix(dtm_uni_weighted %*% glove_aligned)
  den <- pmax(Matrix::rowSums(dtm_uni_weighted), 1e-9)
  emb <- num / den
  emb[!is.finite(emb)] <- 0
  emb
}

log_step("3c. LSA (truncated SVD) over the TF-IDF uni+bigram DTM")
N_LSA <- 180L
lsa   <- LatentSemanticAnalysis$new(n_topics = N_LSA)
lsa_train <- as.matrix(fit_transform(dtm_train_tfidf, lsa))
cat(sprintf("LSA components: %d\n", ncol(lsa_train)))

log_step("3d. Stylometric features (deception-cue literature)")
FIRST_SG <- c("i","me","my","mine","myself")
FIRST_PL <- c("we","us","our","ours","ourselves")
SPATIAL  <- c("room","bathroom","floor","location","small","size","bed","street",
              "elevator","lobby","view","window","door","parking","price","block")
EMOTION  <- c("amazing","wonderful","luxurious","experience","vacation","husband",
              "wife","family","definitely","recommend","best","great","perfect")

style_features <- function(txt) {
  low   <- tolower(txt)
  words <- str_extract_all(low, "[a-z']+")
  nw    <- pmax(vapply(words, length, integer(1)), 1L)
  rate  <- function(set) vapply(words, function(w) sum(w %in% set), integer(1)) / nw
  data.frame(
    st_nwords    = log1p(nw),
    st_nchars    = log1p(nchar(txt)),
    st_avgwlen   = vapply(words, function(w) if (length(w)) mean(nchar(w)) else 0, numeric(1)),
    st_nsent     = log1p(str_count(txt, "[.!?]+") + 1),
    st_avgsentlen= nw / pmax(str_count(txt, "[.!?]+") + 1, 1),
    st_ttr       = vapply(words, function(w) if (length(w)) length(unique(w))/length(w) else 0, numeric(1)),
    st_excl      = str_count(txt, "!") / nw * 100,
    st_quest     = str_count(txt, "\\?") / nw * 100,
    st_comma     = str_count(txt, ",") / nw * 100,
    st_digit     = str_count(txt, "[0-9]") / nw * 100,
    st_upper     = str_count(txt, "[A-Z]") / pmax(nchar(txt), 1) * 100,
    st_i         = rate(FIRST_SG) * 100,
    st_we        = rate(FIRST_PL) * 100,
    st_spatial   = rate(SPATIAL)  * 100,
    st_emotion   = rate(EMOTION)  * 100
  )
}

# ---- 3e. One function turning raw text into the full feature matrix ----------
# Used for train, test AND every LIME permutation, so the explanation
# describes exactly the model that was scored.
build_features <- function(texts) {
  texts <- as.character(texts)
  it_u <- itoken(texts, prep_fun, tok_fun, progressbar = FALSE)
  it_b <- itoken(texts, prep_fun, tok_fun, progressbar = FALSE)

  dtm_u <- create_dtm(it_u, vec_uni)
  dtm_u_w <- transform(dtm_u, tfidf_uni)
  gl <- doc_embed(dtm_u_w)
  colnames(gl) <- paste0("glove_", seq_len(ncol(gl)))

  dtm_b <- create_dtm(it_b, vectorizer)
  dtm_b_w <- transform(dtm_b, tfidf)
  ls <- as.matrix(transform(dtm_b_w, lsa))
  colnames(ls) <- paste0("lsa_", seq_len(ncol(ls)))

  out <- cbind(as.data.frame(gl), as.data.frame(ls), style_features(texts))
  out[!is.finite(as.matrix(out))] <- 0
  out
}

log_step("3f. Building feature matrices")
X_train <- build_features(train_texts)
X_test  <- build_features(test_texts)
cat(sprintf("Feature matrix: %d x %d  (%d GloVe + %d LSA + %d stylometric)\n",
            nrow(X_train), ncol(X_train), GLOVE_DIM, N_LSA, 15))
saveRDS(list(train = X_train, test = X_test), op("feature_matrices.rds"))

# --------------------------------------------- 4. NEURAL NETWORK + CV ---------
log_step("4. Training neural network with repeated cross-validation")
cl <- makePSOCKcluster(max(1, parallel::detectCores() - 1)); registerDoParallel(cl)

train_ctrl <- trainControl(
  method = "repeatedcv", number = 5, repeats = 2,
  summaryFunction = twoClassSummary, classProbs = TRUE,
  savePredictions = "final", verboseIter = FALSE, allowParallel = TRUE)

# With 295 correlated inputs and only 1,280 training rows, wide hidden layers
# just memorise - pilot runs put the optimum at a narrow layer with strong
# weight decay, so the grid concentrates its budget there instead of spending
# it on 32-unit networks that never win.
tune_grid <- expand.grid(size  = c(2, 4, 6, 10),
                         decay = c(0.1, 0.5, 1, 2, 5))

set.seed(42)
nnet_model <- fit_or_load("nnet", train(
  x = X_train, y = y_train,
  method = "nnet", metric = "ROC",
  trControl = train_ctrl, tuneGrid = tune_grid,
  preProc = c("center","scale"),
  trace = FALSE, maxit = 200, MaxNWts = 60000))
print(nnet_model$bestTune)

# ---- 4b. Bagged neural network around the winning region ---------------------
# A single nnet fit is sensitive to its random weight initialisation. avNNet
# averages several independently-initialised networks, which usually buys a
# point or two of accuracy and markedly steadier probabilities.
log_step("4b. Bagged neural network (avNNet)")
bs <- nnet_model$bestTune$size; bd <- nnet_model$bestTune$decay
av_grid <- expand.grid(size  = unique(pmax(2, c(bs, bs * 2))),
                       decay = unique(c(bd, bd * 2)),
                       bag   = FALSE)
set.seed(42)
avnnet_model <- fit_or_load("avnnet", train(
  x = X_train, y = y_train, method = "avNNet", metric = "ROC",
  trControl = train_ctrl, tuneGrid = av_grid, preProc = c("center","scale"),
  repeats = 5, trace = FALSE, maxit = 200, MaxNWts = 60000))
print(avnnet_model$bestTune)

# ---- Baselines for context
log_step("4c. Baselines: elastic-net logistic + random forest")
set.seed(42)
glm_model <- fit_or_load("glmnet", train(
  x = X_train, y = y_train, method = "glmnet", metric = "ROC",
  trControl = train_ctrl, preProc = c("center","scale"), tuneLength = 10))
set.seed(42)
rf_model  <- fit_or_load("ranger", train(
  x = X_train, y = y_train, method = "ranger", metric = "ROC",
  trControl = train_ctrl, num.trees = 500,
  tuneGrid = expand.grid(mtry = c(15, 40), splitrule = "gini",
                         min.node.size = c(1, 5))))
stopCluster(cl); registerDoSEQ()

saveRDS(nnet_model, op("nnet_model_cv.rds"))
saveRDS(avnnet_model, op("avnnet_model_cv.rds"))
write.csv(nnet_model$results, op("nnet_cv_results.csv"), row.names = FALSE)

# ------------------------------------------------- 5. TEST EVALUATION ---------
log_step("5. Held-out test performance")
evaluate <- function(model, name) {
  pr <- predict(model, newdata = X_test, type = "prob")
  cl <- predict(model, newdata = X_test)
  cm <- confusionMatrix(cl, y_test, positive = "deceptive")
  ro <- roc(y_test, pr$deceptive, levels = c("truthful","deceptive"),
            direction = "<", quiet = TRUE)
  list(name = name, probs = pr, class = cl, cm = cm, roc = ro,
       auc = as.numeric(auc(ro)))
}
res_nnet <- evaluate(nnet_model,   "Neural Network")
res_av   <- evaluate(avnnet_model, "Neural Network (bagged)")
res_glm  <- evaluate(glm_model,  "Elastic-net Logistic")
res_rf   <- evaluate(rf_model,   "Random Forest")

cat("\n---- NEURAL NETWORK, TEST SET ----\n"); print(res_nnet$cm)
cat(sprintf("Test ROC AUC: %.4f\n", res_nnet$auc))

metrics_row <- function(r) {
  b <- r$cm$byClass; o <- r$cm$overall
  data.frame(Model = r$name,
             Accuracy = unname(o["Accuracy"]),
             AccLower = unname(o["AccuracyLower"]),
             AccUpper = unname(o["AccuracyUpper"]),
             Kappa = unname(o["Kappa"]),
             AUC = r$auc,
             Sensitivity = unname(b["Sensitivity"]),
             Specificity = unname(b["Specificity"]),
             Precision = unname(b["Pos Pred Value"]),
             Recall = unname(b["Sensitivity"]),
             F1 = unname(b["F1"]),
             BalancedAccuracy = unname(b["Balanced Accuracy"]))
}
all_metrics <- bind_rows(metrics_row(res_nnet), metrics_row(res_av),
                         metrics_row(res_glm), metrics_row(res_rf))
write.csv(all_metrics, op("model_test_metrics.csv"), row.names = FALSE)
write.csv(metrics_row(res_nnet), op("nnet_test_metrics.csv"), row.names = FALSE)
print(all_metrics)

out_df <- data.frame(text = test_texts, true_label = y_test,
                     pred_label = as.character(res_nnet$class),
                     prob_deceptive = res_nnet$probs$deceptive,
                     prob_truthful  = res_nnet$probs$truthful,
                     correct = res_nnet$class == y_test)
write.csv(out_df, op("test_predictions.csv"), row.names = FALSE)

# ------------------------------------------------- 6. VISUALISATIONS ----------
log_step("6. Visualisations")

## 6a. CV tuning surface -------------------------------------------------------
r <- nnet_model$results
p_roc <- ggplot(r, aes(factor(size), ROC, colour = factor(decay), group = factor(decay))) +
  geom_line(linewidth = .9) + geom_point(size = 2.4) +
  geom_errorbar(aes(ymin = ROC - ROCSD, ymax = ROC + ROCSD), width = .12, alpha = .35) +
  scale_colour_viridis_d(option = "C", end = .85) +
  labs(title = "Cross-validated ROC AUC across the tuning grid",
       subtitle = "5-fold CV, 2 repeats - error bars = 1 SD across resamples",
       x = "Hidden units (size)", y = "CV ROC AUC", colour = "Weight decay")
ggsave(op("02_cv_roc_tuning.png"), p_roc, width = 8.5, height = 5, dpi = 150)

p_heat <- ggplot(r, aes(factor(size), factor(decay), fill = ROC)) +
  geom_tile(colour = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%.3f", ROC)), size = 3.4,
            colour = ifelse(r$ROC > mean(r$ROC), "white", "grey15")) +
  scale_fill_viridis_c(option = "D") +
  labs(title = "Tuning heatmap - CV ROC AUC",
       subtitle = sprintf("Best: size = %d, decay = %g",
                          nnet_model$bestTune$size, nnet_model$bestTune$decay),
       x = "Hidden units (size)", y = "Weight decay", fill = "ROC")
ggsave(op("03_cv_tuning_heatmap.png"), p_heat, width = 8, height = 5, dpi = 150)

acc_long <- r %>%
  transmute(size, decay, Sensitivity = Sens, Specificity = Spec, ROC) %>%
  pivot_longer(c(Sensitivity, Specificity, ROC), names_to = "metric", values_to = "value")
p_acc <- ggplot(acc_long, aes(factor(size), value, colour = factor(decay), group = factor(decay))) +
  geom_line(linewidth = .8) + geom_point(size = 2) +
  facet_wrap(~metric, scales = "free_y") +
  scale_colour_viridis_d(option = "C", end = .85) +
  labs(title = "CV metrics across the tuning grid",
       x = "Hidden units (size)", y = NULL, colour = "Weight decay")
ggsave(op("04_cv_metrics_grid.png"), p_acc, width = 11, height = 4.4, dpi = 150)

## 6b. Resampling distributions -----------------------------------------------
resamps <- resamples(list(`Neural Net` = nnet_model,
                          `Neural Net (bagged)` = avnnet_model,
                          `Elastic-net` = glm_model,
                          `Random Forest` = rf_model))
rs_long <- resamps$values %>%
  pivot_longer(-Resample, names_to = "key", values_to = "value") %>%
  separate(key, c("Model","Metric"), sep = "~")
p_res <- ggplot(rs_long, aes(fct_reorder(Model, value), value, fill = Model)) +
  geom_boxplot(width = .55, alpha = .8, outlier.alpha = .4) +
  facet_wrap(~Metric, scales = "free_x") + coord_flip() +
  scale_fill_viridis_d(option = "D", end = .85, guide = "none") +
  labs(title = "Cross-validation resampling distributions",
       subtitle = sprintf("%d resamples (5-fold x 2 repeats)", nlevels(factor(resamps$values$Resample))), x = NULL, y = NULL)
ggsave(op("05_resample_distributions.png"), p_res, width = 11, height = 4.4, dpi = 150)

## 6c. Confusion matrix -------------------------------------------------------
cm_tab <- as.data.frame(res_nnet$cm$table)
cm_tab <- cm_tab %>% group_by(Reference) %>% mutate(pct = Freq / sum(Freq)) %>% ungroup()
p_cm <- ggplot(cm_tab, aes(Reference, fct_rev(Prediction), fill = pct)) +
  geom_tile(colour = "white", linewidth = 2) +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, 100*pct)),
            size = 5, fontface = "bold",
            colour = ifelse(cm_tab$pct > .5, "white", "grey20")) +
  scale_fill_gradient(low = "#EAF2F8", high = "#1B4965", guide = "none") +
  labs(title = "Confusion matrix - neural network on held-out test set",
       subtitle = sprintf("Accuracy %.1f%% (95%% CI %.1f-%.1f%%) | Kappa %.3f | AUC %.3f",
                          100*res_nnet$cm$overall["Accuracy"],
                          100*res_nnet$cm$overall["AccuracyLower"],
                          100*res_nnet$cm$overall["AccuracyUpper"],
                          res_nnet$cm$overall["Kappa"], res_nnet$auc),
       x = "True label", y = "Predicted label")
ggsave(op("06_confusion_matrix.png"), p_cm, width = 7, height = 5.4, dpi = 150)

## 6d. ROC + PR curves --------------------------------------------------------
roc_df <- bind_rows(lapply(list(res_nnet, res_av, res_glm, res_rf), function(z)
  data.frame(fpr = 1 - z$roc$specificities, tpr = z$roc$sensitivities,
             Model = sprintf("%s (AUC %.3f)", z$name, z$auc))))
p_rocc <- ggplot(roc_df, aes(fpr, tpr, colour = Model)) +
  geom_abline(linetype = 2, colour = "grey65") +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = c("#D1495B","#F4A261","#2E86AB","#8AC926")) +
  coord_equal() +
  labs(title = "ROC curves on the held-out test set",
       x = "False positive rate", y = "True positive rate", colour = NULL) +
  theme(legend.position = "inside", legend.position.inside = c(.65, .22))

pr_curve <- function(z) {
  cds <- coords(z$roc, "all", ret = c("recall","precision"), transpose = FALSE)
  cds$Model <- z$name; cds[complete.cases(cds), ]
}
pr_df <- bind_rows(lapply(list(res_nnet, res_av, res_glm, res_rf), pr_curve))
p_pr <- ggplot(pr_df, aes(recall, precision, colour = Model)) +
  geom_line(linewidth = 1) +
  geom_hline(yintercept = mean(y_test == "deceptive"), linetype = 2, colour = "grey65") +
  scale_colour_manual(values = c("#D1495B","#F4A261","#2E86AB","#8AC926")) +
  coord_equal() +
  labs(title = "Precision-Recall curves", subtitle = "Positive class = deceptive",
       x = "Recall", y = "Precision", colour = NULL) +
  theme(legend.position = "inside", legend.position.inside = c(.35, .22))
ggsave(op("07_roc_pr_curves.png"), p_rocc + p_pr, width = 12, height = 5.6, dpi = 150)

## 6e. Predicted probability distribution + calibration -----------------------
p_dist <- ggplot(out_df, aes(prob_deceptive, fill = true_label)) +
  geom_histogram(bins = 40, alpha = .7, position = "identity", colour = NA) +
  geom_vline(xintercept = .5, linetype = 2) +
  scale_fill_manual(values = PAL) +
  labs(title = "Predicted P(deceptive) by true class",
       subtitle = "Separation between the two humps = discriminative power",
       x = "P(deceptive)", y = "Reviews", fill = "True label") +
  theme(legend.position = "top")

calib <- out_df %>%
  mutate(bin = cut(prob_deceptive, breaks = seq(0, 1, .1), include.lowest = TRUE)) %>%
  group_by(bin) %>%
  summarise(mid = mean(prob_deceptive), obs = mean(true_label == "deceptive"), n = n())
p_cal <- ggplot(calib, aes(mid, obs)) +
  geom_abline(linetype = 2, colour = "grey60") +
  geom_line(colour = "#1B4965", linewidth = .9) +
  geom_point(aes(size = n), colour = "#1B4965") +
  scale_size_continuous(range = c(2, 7)) +
  coord_equal(xlim = c(0,1), ylim = c(0,1)) +
  labs(title = "Calibration curve", subtitle = "How honest are the probabilities?",
       x = "Mean predicted P(deceptive)", y = "Observed fraction deceptive", size = "n")
ggsave(op("08_probability_calibration.png"), p_dist + p_cal, width = 12.5, height = 5.4, dpi = 150)

## 6f. Model comparison bar chart ---------------------------------------------
bench <- all_metrics %>%
  select(Model, Accuracy, AUC, F1, `Balanced Acc.` = BalancedAccuracy) %>%
  bind_rows(data.frame(Model = "RF on bag-of-words (course notebook)",
                       Accuracy = 0.8375, AUC = NA, F1 = NA, `Balanced Acc.` = 0.8380,
                       check.names = FALSE)) %>%
  pivot_longer(-Model, names_to = "Metric", values_to = "Value") %>%
  filter(!is.na(Value))
p_bench <- ggplot(bench, aes(fct_reorder(Model, Value), Value, fill = Model)) +
  geom_col(width = .68) +
  geom_text(aes(label = sprintf("%.3f", Value)), hjust = -0.12, size = 3.4) +
  facet_wrap(~Metric, nrow = 1) + coord_flip(ylim = c(0, 1.08)) +
  scale_fill_viridis_d(option = "D", end = .9, guide = "none") +
  labs(title = "Model comparison on the held-out test set",
       subtitle = "Embedding + LSA + stylometric features vs the course bag-of-words benchmark",
       x = NULL, y = NULL)
ggsave(op("09_model_comparison.png"), p_bench, width = 13, height = 4.6, dpi = 150)

## 6g. Network structure + variable importance --------------------------------
best_nnet <- nnet_model$finalModel
imp <- tryCatch({
  o <- olden(best_nnet, bar_plot = FALSE)
  data.frame(feature = rownames(o), importance = o$importance)
}, error = function(e) {
  v <- varImp(nnet_model)$importance
  data.frame(feature = rownames(v), importance = v[[1]])
})
imp <- imp %>% mutate(block = case_when(str_starts(feature, "glove_") ~ "GloVe embedding",
                                        str_starts(feature, "lsa_")   ~ "LSA topic",
                                        TRUE ~ "Stylometric"))
write.csv(imp %>% arrange(desc(abs(importance))), op("nnet_variable_importance.csv"),
          row.names = FALSE)

top_imp <- imp %>% slice_max(abs(importance), n = 25)
p_imp <- ggplot(top_imp, aes(fct_reorder(feature, abs(importance)), importance, fill = block)) +
  geom_col(width = .72) + coord_flip() +
  scale_fill_manual(values = c("GloVe embedding" = "#2E86AB",
                               "LSA topic" = "#8AC926",
                               "Stylometric" = "#D1495B")) +
  labs(title = "Top 25 inputs by Olden connection-weight importance",
       subtitle = "Positive = pushes towards the model's positive output node",
       x = NULL, y = "Olden importance", fill = "Feature block")
ggsave(op("10_variable_importance.png"), p_imp, width = 9, height = 7, dpi = 150)

blockshare <- imp %>% group_by(block) %>%
  summarise(total = sum(abs(importance))) %>% mutate(share = total/sum(total))
p_block <- ggplot(blockshare, aes(fct_reorder(block, share), share, fill = block)) +
  geom_col(width = .6) +
  geom_text(aes(label = percent(share, .1)), hjust = -.12) +
  coord_flip(ylim = c(0, max(blockshare$share)*1.25)) +
  scale_fill_manual(values = c("GloVe embedding" = "#2E86AB",
                               "LSA topic" = "#8AC926",
                               "Stylometric" = "#D1495B"), guide = "none") +
  scale_y_continuous(labels = percent) +
  labs(title = "Where the signal lives", subtitle = "Share of total |Olden importance| by feature block",
       x = NULL, y = NULL)
ggsave(op("11_feature_block_share.png"), p_block, width = 8, height = 3.6, dpi = 150)

# Schematic network diagram on the most important inputs (a full 295-input
# plot is unreadable, so we refit a small illustrative net on the top inputs)
top15 <- top_imp %>% slice_max(abs(importance), n = 12) %>% pull(feature)
set.seed(42)
schematic <- nnet(x = scale(as.matrix(X_train[, top15])),
                  y = as.numeric(y_train == "deceptive"),
                  size = min(6, nnet_model$bestTune$size), decay = nnet_model$bestTune$decay,
                  maxit = 400, trace = FALSE, entropy = TRUE)
png(op("12_nnet_structure_schematic.png"), width = 1200, height = 850, res = 120)
par(mar = c(1,1,3,1))
plotnet(schematic, alpha = .6, circle_col = "#BFD7EA", pos_col = "#2E86AB",
        neg_col = "#D1495B", x_names = top15, y_names = "P(deceptive)")
title(main = sprintf("Schematic of the fitted architecture (top %d inputs, %d hidden units)",
                     length(top15), min(6, nnet_model$bestTune$size)))
dev.off()

png(op("13_nnet_structure_full.png"), width = 2200, height = 1500, res = 130)
par(mar = c(1,1,3,1))
try(plotnet(best_nnet, alpha = .25, circle_col = "#BFD7EA", pos_col = "#2E86AB",
            neg_col = "#D1495B", circle_cex = 1.6, cex_val = .3, max_sp = TRUE))
title(main = sprintf("Full trained network: %d inputs -> %d hidden -> 1 output",
                     ncol(X_train), nnet_model$bestTune$size))
dev.off()

## 6h. Corpus-level word signal (context for the LIME semantics) --------------
dtm_bin <- create_dtm(itoken(train_texts, prep_fun, tok_fun, progressbar = FALSE), vec_uni)
dtm_bin <- as(dtm_bin > 0, "dgCMatrix")
n_dec <- sum(y_train == "deceptive"); n_tru <- sum(y_train == "truthful")
c_dec <- Matrix::colSums(dtm_bin[y_train == "deceptive", , drop = FALSE])
c_tru <- Matrix::colSums(dtm_bin[y_train == "truthful",  , drop = FALSE])
logodds <- log(((c_dec + 1)/(n_dec + 2)) / ((c_tru + 1)/(n_tru + 2)))
word_signal <- data.frame(word = colnames(dtm_bin), logodds = logodds,
                          n = as.numeric(c_dec + c_tru)) %>%
  filter(n >= 25) %>% arrange(desc(logodds))
write.csv(word_signal, op("word_log_odds.csv"), row.names = FALSE)

top_words <- bind_rows(head(word_signal, 22), tail(word_signal, 22)) %>%
  mutate(side = ifelse(logodds > 0, "Deceptive cue", "Truthful cue"))
p_words <- ggplot(top_words, aes(fct_reorder(word, logodds), logodds, fill = side)) +
  geom_col(width = .72) + coord_flip() +
  scale_fill_manual(values = c("Deceptive cue" = "#D1495B", "Truthful cue" = "#2E86AB")) +
  labs(title = "Most discriminative words in the training corpus",
       subtitle = "Smoothed log-odds of appearing in a deceptive vs truthful review",
       x = NULL, y = "log-odds (deceptive / truthful)", fill = NULL)
ggsave(op("14_discriminative_words.png"), p_words, width = 9.5, height = 8, dpi = 150)

png(op("15_wordclouds.png"), width = 1600, height = 850, res = 140)
par(mfrow = c(1,2), mar = c(0,0,3,0))
set.seed(1)
wd <- head(word_signal, 90)
wordcloud(wd$word, abs(wd$logodds), scale = c(3.4,.6), random.order = FALSE,
          colors = brewer.pal(8,"Reds")[4:8]); title("Deceptive-leaning vocabulary")
wt <- tail(word_signal, 90)
wordcloud(wt$word, abs(wt$logodds), scale = c(3.4,.6), random.order = FALSE,
          colors = brewer.pal(8,"Blues")[4:8]); title("Truthful-leaning vocabulary")
dev.off()

# ------------------------------------------------------ 7. LIME --------------
log_step("7. LIME explanations on raw text")

fake_model <- structure(list(levels = levels(y_train)), class = "review_nnet")
.S3method("model_type", "review_nnet", function(x, ...) "classification")
.S3method("predict_model", "review_nnet", function(x, newdata, type = "prob", ...) {
  as.data.frame(predict(nnet_model, newdata = newdata, type = "prob"))
})

explainer <- lime(train_texts, model = fake_model,
                  preprocess = function(txt) build_features(txt))

# Explain a deliberately informative set: confident hits from both classes and
# the model's two worst mistakes.
ord <- order(out_df$prob_deceptive)
pick <- unique(c(
  which(out_df$true_label == "deceptive" & out_df$correct)[
    order(-out_df$prob_deceptive[out_df$true_label == "deceptive" & out_df$correct])][1:2],
  which(out_df$true_label == "truthful"  & out_df$correct)[
    order(out_df$prob_deceptive[out_df$true_label == "truthful" & out_df$correct])][1:2],
  which(!out_df$correct)[order(-abs(out_df$prob_deceptive[!out_df$correct] - .5))][1:2]))
pick <- pick[!is.na(pick)]
cases <- test_texts[pick]
cat(sprintf("Explaining %d test reviews (indices: %s)\n",
            length(cases), paste(pick, collapse = ", ")))

set.seed(42)
t0 <- Sys.time()
explanations <- lime::explain(
  x = cases, explainer = explainer,
  n_labels = 1, n_features = 10,
  n_permutations = 1500, feature_select = "highest_weights")
cat(sprintf("LIME time: %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))

expl_out <- explanations %>%
  mutate(review_index = pick[case],
         true_label   = as.character(out_df$true_label[pick[case]]),
         pred_label   = out_df$pred_label[pick[case]],
         p_deceptive  = out_df$prob_deceptive[pick[case]],
         correct      = out_df$correct[pick[case]])
write.csv(expl_out %>% select(-data, -prediction), op("lime_explanations.csv"),
          row.names = FALSE)

png(op("16_lime_features.png"), width = 1700, height = 1150, res = 130)
print(plot_features(explanations, ncol = 2))
dev.off()

png(op("17_lime_heatmap.png"), width = 1500, height = 900, res = 130)
print(plot_explanations(explanations))
dev.off()

# Custom, presentation-grade LIME panel with the outcome baked into the label
lab <- expl_out %>% distinct(case, review_index, true_label, pred_label, p_deceptive, correct) %>%
  mutate(facet = sprintf("Review #%d | true: %s | pred: %s (p=%.2f) %s",
                         review_index, true_label, pred_label, p_deceptive,
                         ifelse(correct, "✓", "✗")))
expl_plot <- expl_out %>% left_join(lab %>% select(case, facet), by = "case") %>%
  mutate(direction = ifelse(feature_weight > 0,
                            paste("supports", label), paste("contradicts", label)))
p_lime <- ggplot(expl_plot, aes(fct_reorder(paste0(feature, "__", case), feature_weight),
                                feature_weight, fill = feature_weight > 0)) +
  geom_col(width = .72) + coord_flip() +
  facet_wrap(~facet, scales = "free", ncol = 2) +
  scale_x_discrete(labels = function(x) sub("__.*$", "", x)) +
  scale_fill_manual(values = c(`TRUE` = "#D1495B", `FALSE` = "#2E86AB"),
                    labels = c(`TRUE` = "supports the predicted class",
                               `FALSE` = "contradicts it"), name = NULL) +
  labs(title = "LIME: which words drove each prediction",
       subtitle = "Local surrogate weights - red pushes toward the predicted label, blue pulls away",
       x = NULL, y = "LIME weight") +
  theme(legend.position = "top", strip.text = element_text(face = "bold", size = 9))
ggsave(op("18_lime_annotated.png"), p_lime, width = 13, height = 3.1 * ceiling(length(pick)/2),
       dpi = 150, limitsize = FALSE)

# ---- Word-highlighted HTML rendering of the explanations --------------------
# lime::plot_text_explanations needs pandoc to write a self-contained widget,
# which is not guaranteed to be installed, so we render the highlighted text
# ourselves. Every word LIME selected is shaded by the sign and size of its
# local weight, in-line in the original review.
esc <- function(x) {
  x <- gsub("&", "&amp;", x, fixed = TRUE)
  x <- gsub("<", "&lt;",  x, fixed = TRUE)
  gsub(">", "&gt;", x, fixed = TRUE)
}
render_case <- function(i) {
  ii  <- pick[i]
  ex  <- expl_out %>% filter(case == i)
  if (nrow(ex) == 0) return("")
  wmap <- setNames(ex$feature_weight, tolower(ex$feature))
  mx   <- max(abs(wmap))
  toks <- str_split(test_texts[ii], "(?<=\\s)|(?=\\s)")[[1]]
  toks <- toks[nchar(toks) > 0]
  spans <- vapply(toks, function(tk) {
    key <- tolower(str_replace_all(tk, "[^A-Za-z']", ""))
    if (nchar(key) && key %in% names(wmap)) {
      w   <- wmap[[key]]
      a   <- round(0.15 + 0.65 * abs(w) / mx, 3)
      col <- if (w > 0) sprintf("rgba(209,73,91,%s)", a) else sprintf("rgba(46,134,171,%s)", a)
      sprintf('<span class="hl" style="background:%s" title="LIME weight %+.4f">%s</span>',
              col, w, esc(tk))
    } else esc(tk)
  }, character(1))

  ok  <- out_df$correct[ii]
  sprintf(
    '<section class="card">
       <div class="hdr">
         <h2>Test review #%d</h2>
         <span class="badge %s">%s</span>
       </div>
       <div class="meta">True label: <b>%s</b> &nbsp;|&nbsp; Predicted: <b>%s</b>
         &nbsp;|&nbsp; P(deceptive) = <b>%.3f</b> &nbsp;|&nbsp; explaining
         <b>%s</b> &nbsp;|&nbsp; local surrogate R&sup2; = %.3f</div>
       <div class="bar"><div class="fill" style="width:%.1f%%"></div></div>
       <p class="txt">%s</p>
       <table class="wt"><tr><th>word</th><th>LIME weight</th><th>direction</th></tr>%s</table>
     </section>',
    ii, if (ok) "ok" else "bad", if (ok) "correct" else "misclassified",
    as.character(out_df$true_label[ii]), out_df$pred_label[ii],
    out_df$prob_deceptive[ii], ex$label[1], ex$model_r2[1],
    100 * out_df$prob_deceptive[ii],
    paste(spans, collapse = ""),
    paste(sprintf("<tr><td>%s</td><td>%+.4f</td><td>%s</td></tr>",
                  esc(ex$feature), ex$feature_weight,
                  ifelse(ex$feature_weight > 0,
                         paste("towards", ex$label), paste("away from", ex$label))),
          collapse = ""))
}

html <- sprintf('<meta charset="utf-8"><title>LIME explanations</title>
<style>
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;
      margin:32px auto;padding:0 20px;color:#1c2733;line-height:1.55}
 h1{font-size:26px;margin-bottom:4px}
 .lede{color:#5b6b7c;margin-top:0}
 .legend{display:flex;gap:18px;align-items:center;margin:18px 0 26px;font-size:14px}
 .sw{display:inline-block;width:16px;height:16px;border-radius:3px;
     vertical-align:-3px;margin-right:6px}
 .card{border:1px solid #e2e8ee;border-radius:10px;padding:20px 22px;margin-bottom:26px;
       background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.05)}
 .hdr{display:flex;align-items:center;gap:12px}
 .hdr h2{font-size:18px;margin:0}
 .badge{font-size:12px;font-weight:600;padding:3px 10px;border-radius:99px;color:#fff}
 .badge.ok{background:#2a9d8f} .badge.bad{background:#d1495b}
 .meta{color:#5b6b7c;font-size:13px;margin:8px 0 10px}
 .bar{height:7px;background:#e9eef3;border-radius:99px;overflow:hidden;margin-bottom:14px}
 .fill{height:100%%;background:linear-gradient(90deg,#2E86AB,#D1495B)}
 .txt{font-size:15px;background:#fbfcfd;padding:14px 16px;border-radius:8px;
      border:1px solid #eef2f6}
 .hl{border-radius:3px;padding:1px 2px}
 table.wt{border-collapse:collapse;margin-top:14px;font-size:13px;width:100%%}
 table.wt th,table.wt td{border-bottom:1px solid #eef2f6;padding:6px 8px;text-align:left}
 table.wt th{color:#5b6b7c;font-weight:600}
</style>
<h1>LIME explanations - deceptive review detector</h1>
<p class="lede">Each review is scored by the tuned neural network. LIME fits a local
linear surrogate around that single prediction, so the shading below shows which
words moved <em>this</em> review towards or away from the label the model chose.</p>
<div class="legend">
  <span><span class="sw" style="background:rgba(209,73,91,.65)"></span>pushes towards the predicted label</span>
  <span><span class="sw" style="background:rgba(46,134,171,.65)"></span>pushes away from it</span>
  <span>shade intensity = magnitude of the local weight</span>
</div>
%s', paste(vapply(seq_along(pick), render_case, character(1)), collapse = "\n"))

writeLines(html, op("19_lime_text_highlight.html"))
cat("Wrote self-contained LIME highlight page.\n")

# lime's own widget too, when pandoc happens to be available
tryCatch({
  w <- plot_text_explanations(explanations)
  htmlwidgets::saveWidget(w, file.path(normalizePath(OUT), "19b_lime_widget.html"),
                          selfcontained = TRUE)
}, error = function(e)
  cat("lime::plot_text_explanations widget skipped (needs pandoc):",
      conditionMessage(e), "\n"))

# Aggregate LIME view: which words recur as evidence across explained reviews
agg <- expl_out %>% group_by(feature, label) %>%
  summarise(mean_w = mean(feature_weight), n = n(), .groups = "drop") %>%
  arrange(desc(abs(mean_w))) %>% head(30)
p_agg <- ggplot(agg, aes(fct_reorder(feature, mean_w), mean_w, fill = label)) +
  geom_col(width = .7) + coord_flip() +
  scale_fill_manual(values = PAL) +
  labs(title = "Recurring LIME evidence across the explained reviews",
       subtitle = "Mean local weight per word, coloured by the class it was explaining",
       x = NULL, y = "Mean LIME weight", fill = "Explained label")
ggsave(op("20_lime_aggregate.png"), p_agg, width = 9.5, height = 7, dpi = 150)

sink(op("lime_text_explanations.txt"))
cat("LIME EXPLANATIONS - deceptive review detector\n")
cat(strrep("=", 78), "\n")
for (i in seq_along(pick)) {
  ii <- pick[i]
  cat(sprintf("\n\n--- Test review #%d ---\n", ii))
  cat(sprintf("True label : %s\nPredicted  : %s (P(deceptive) = %.3f)  %s\n\n",
              out_df$true_label[ii], out_df$pred_label[ii], out_df$prob_deceptive[ii],
              ifelse(out_df$correct[ii], "CORRECT", "MISCLASSIFIED")))
  cat("TEXT:\n"); cat(strwrap(test_texts[ii], width = 76), sep = "\n")
  cat("\n\nTOP LOCAL EVIDENCE:\n")
  ei <- expl_out %>% filter(case == i) %>% arrange(desc(abs(feature_weight))) %>%
    transmute(word = feature, weight = round(feature_weight, 4),
              pushes = ifelse(feature_weight > 0, paste("toward", label),
                              paste("away from", label)))
  print(as.data.frame(ei), row.names = FALSE)
  cat(sprintf("\nLocal surrogate R^2: %.3f\n",
              expl_out %>% filter(case == i) %>% pull(model_r2) %>% .[1]))
}
sink()

# ------------------------------------------------------- 8. SUMMARY ----------
log_step("8. Summary")
cat("\nBest tuning parameters:\n"); print(nnet_model$bestTune)
cat("\nTop 5 CV configurations:\n")
print(nnet_model$results %>% arrange(desc(ROC)) %>% head(5) %>%
        select(size, decay, ROC, Sens, Spec, ROCSD))
cat("\nTest-set metrics:\n"); print(all_metrics)
cat(sprintf("\nNeural network test accuracy: %.2f%%   AUC: %.4f\n",
            100*res_nnet$cm$overall["Accuracy"], res_nnet$auc))
cat(sprintf("Bagged neural network  : %.2f%%   AUC: %.4f\n",
            100*res_av$cm$overall["Accuracy"], res_av$auc))

writeLines(capture.output({
  cat("DECEPTIVE REVIEW DETECTION - RUN SUMMARY\n"); cat(strrep("=", 60), "\n\n")
  cat("Features:", ncol(X_train), sprintf("(%d GloVe + %d LSA + 15 stylometric)\n\n", GLOVE_DIM, N_LSA))
  cat("Best nnet tune:\n"); print(nnet_model$bestTune)
  cat("\nTest metrics:\n"); print(all_metrics)
  cat("\nConfusion matrix (neural network):\n"); print(res_nnet$cm)
}), op("run_summary.txt"))

cat("\nAll outputs written to ./outputs/\n")
print(sort(list.files(OUT)))
