# ==============================================================================
# LSA-only neural network + master comparison across every model trained.
# The ablation showed the GloVe block was not earning its place; this trains the
# same architecture on the LSA block alone and puts all models on one chart.
# ==============================================================================
suppressPackageStartupMessages({
  library(caret); library(dplyr); library(stringr); library(pROC); library(nnet)
  library(ggplot2); library(tidyr); library(forcats); library(viridis)
  library(patchwork); library(scales)
})
set.seed(42)
OUT <- "outputs"; op <- function(f) file.path(OUT, f)
theme_set(theme_minimal(base_size = 12) +
          theme(plot.title = element_text(face = "bold", size = 14),
                plot.subtitle = element_text(colour = "grey35"),
                panel.grid.minor = element_blank()))

fit_or_load <- function(name, expr) {
  f <- op(paste0("_cache_", name, ".rds"))
  if (file.exists(f)) { cat(sprintf("[cache] %s\n", name)); return(readRDS(f)) }
  t0 <- Sys.time(); m <- force(expr); saveRDS(m, f)
  cat(sprintf("[fit] %s %.1f min\n", name, as.numeric(difftime(Sys.time(), t0, units="mins")))); m
}

df <- read.csv("deceptive-opinion.csv", stringsAsFactors = FALSE) %>%
  transmute(text = str_squish(text),
            label = factor(deceptive, levels = c("deceptive","truthful"))) %>%
  filter(!is.na(text), nchar(text) > 0)
train_idx <- createDataPartition(df$label, p = 0.8, list = FALSE)[, 1]
y_train <- df$label[train_idx]; y_test <- df$label[-train_idx]
stopifnot(identical(as.character(y_test),
                    as.character(read.csv(op("test_predictions.csv"))$true_label)))

fm <- readRDS(op("feature_matrices.rds")); Xtr <- fm$train; Xte <- fm$test
ls_ <- grep("^lsa_", colnames(Xtr))
Ltr <- Xtr[, ls_]; Lte <- Xte[, ls_]
cat(sprintf("LSA-only feature matrix: %d x %d\n", nrow(Ltr), ncol(Ltr)))

ctrl <- trainControl(method = "repeatedcv", number = 5, repeats = 2,
                     summaryFunction = twoClassSummary, classProbs = TRUE,
                     savePredictions = "final", allowParallel = TRUE)
library(doParallel); cl <- makePSOCKcluster(max(1, parallel::detectCores()-1)); registerDoParallel(cl)

set.seed(42)
lsa_nnet <- fit_or_load("lsa_nnet", train(
  x = Ltr, y = y_train, method = "nnet", metric = "ROC", trControl = ctrl,
  tuneGrid = expand.grid(size = c(2,4,6,10), decay = c(0.1,0.5,1,2,5)),
  preProc = c("center","scale"), trace = FALSE, maxit = 200, MaxNWts = 60000))
print(lsa_nnet$bestTune)

bs <- lsa_nnet$bestTune$size; bd <- lsa_nnet$bestTune$decay
set.seed(42)
lsa_avnnet <- fit_or_load("lsa_avnnet", train(
  x = Ltr, y = y_train, method = "avNNet", metric = "ROC", trControl = ctrl,
  tuneGrid = expand.grid(size = unique(c(bs, max(2, bs %/% 2))),
                         decay = unique(c(bd, bd*2)), bag = FALSE),
  preProc = c("center","scale"), repeats = 5, trace = FALSE,
  maxit = 200, MaxNWts = 60000))
print(lsa_avnnet$bestTune)
stopCluster(cl); registerDoSEQ()

# ---- every model, one table -------------------------------------------------
ev <- function(model, X, name, featlab) {
  pr <- predict(model, newdata = as.data.frame(X), type = "prob")
  cl <- predict(model, newdata = as.data.frame(X))
  cm <- confusionMatrix(cl, y_test, positive = "deceptive")
  ro <- roc(y_test, pr$deceptive, levels = c("truthful","deceptive"),
            direction = "<", quiet = TRUE)
  list(row = data.frame(Model = name, Features = featlab, n = ncol(X),
         Accuracy = unname(cm$overall["Accuracy"]),
         AccLower = unname(cm$overall["AccuracyLower"]),
         AccUpper = unname(cm$overall["AccuracyUpper"]),
         Kappa = unname(cm$overall["Kappa"]), AUC = as.numeric(auc(ro)),
         Sensitivity = unname(cm$byClass["Sensitivity"]),
         Specificity = unname(cm$byClass["Specificity"]),
         Precision = unname(cm$byClass["Pos Pred Value"]),
         F1 = unname(cm$byClass["F1"])),
       roc = ro, cm = cm, probs = pr$deceptive)
}

full <- list(nnet = readRDS(op("_cache_nnet.rds")), avnnet = readRDS(op("_cache_avnnet.rds")),
             glmnet = readRDS(op("_cache_glmnet.rds")), ranger = readRDS(op("_cache_ranger.rds")))
E <- list(
  ev(lsa_avnnet, Lte, "Neural net, bagged",   "LSA only (180)"),
  ev(lsa_nnet,   Lte, "Neural net",           "LSA only (180)"),
  ev(full$avnnet, Xte, "Neural net, bagged",  "GloVe+LSA+style (295)"),
  ev(full$nnet,   Xte, "Neural net",          "GloVe+LSA+style (295)"),
  ev(full$glmnet, Xte, "Elastic-net logistic","GloVe+LSA+style (295)"),
  ev(full$ranger, Xte, "Random forest",       "GloVe+LSA+style (295)"))
master <- bind_rows(lapply(E, `[[`, "row")) %>% arrange(desc(Accuracy))
master$Label <- paste0(master$Model, " — ", master$Features)
cat("\n=== ALL MODELS, HELD-OUT TEST SET ===\n"); print(master, row.names = FALSE)
write.csv(master, op("master_model_comparison.csv"), row.names = FALSE)

cat("\n--- LSA-only bagged net, confusion matrix ---\n"); print(E[[1]]$cm)

# ---- charts -----------------------------------------------------------------
abl <- read.csv(op("ablation_glmnet.csv")) %>%
  mutate(Representation = fct_reorder(Representation, Accuracy))
p_abl <- ggplot(abl, aes(Representation, Accuracy, fill = Accuracy)) +
  geom_col(width = .7) +
  geom_text(aes(label = sprintf("%.1f%%  (%d feats)", 100*Accuracy, n_features)),
            hjust = -.06, size = 3.5) +
  coord_flip(ylim = c(0, 1.06)) +
  scale_fill_viridis_c(option = "D", end = .9, guide = "none") +
  scale_y_continuous(labels = percent) +
  labs(title = "Ablation: which representation actually carries the signal",
       subtitle = "Identical split and identical classifier (elastic-net); only the features change",
       x = NULL, y = "Test accuracy")
ggsave(op("21_ablation.png"), p_abl, width = 11, height = 5, dpi = 150)

mm <- master %>% mutate(Label = fct_reorder(Label, Accuracy))
p_master <- ggplot(mm, aes(Label, Accuracy, fill = Features)) +
  geom_col(width = .68) +
  geom_errorbar(aes(ymin = AccLower, ymax = AccUpper), width = .18, alpha = .5) +
  geom_text(aes(label = sprintf("%.1f%%", 100*Accuracy)), hjust = -.18, size = 3.5) +
  coord_flip(ylim = c(0, 1.04)) +
  scale_fill_manual(values = c("LSA only (180)" = "#2A9D8F",
                               "GloVe+LSA+style (295)" = "#D1495B")) +
  scale_y_continuous(labels = percent) +
  labs(title = "Every model trained, on the same held-out 320 reviews",
       subtitle = "Bars show 95% confidence intervals for accuracy",
       x = NULL, y = "Test accuracy", fill = "Representation") +
  theme(legend.position = "top")
ggsave(op("22_master_comparison.png"), p_master, width = 11, height = 5.4, dpi = 150)

roc_df <- bind_rows(lapply(seq_along(E), function(i)
  data.frame(fpr = 1 - E[[i]]$roc$specificities, tpr = E[[i]]$roc$sensitivities,
             Model = sprintf("%s — %s (AUC %.3f)", E[[i]]$row$Model,
                             E[[i]]$row$Features, E[[i]]$row$AUC))))
p_roc <- ggplot(roc_df, aes(fpr, tpr, colour = Model)) +
  geom_abline(linetype = 2, colour = "grey65") + geom_line(linewidth = .9) +
  scale_colour_viridis_d(option = "H", end = .92) + coord_equal() +
  labs(title = "ROC curves, all six models", x = "False positive rate",
       y = "True positive rate", colour = NULL) +
  theme(legend.position = "right", legend.text = element_text(size = 8))
ggsave(op("23_master_roc.png"), p_roc, width = 11, height = 5.6, dpi = 150)

png(op("24_lsa_confusion.png"), width = 900, height = 700, res = 130)
cmt <- as.data.frame(E[[1]]$cm$table) %>% group_by(Reference) %>%
  mutate(pct = Freq/sum(Freq)) %>% ungroup()
print(ggplot(cmt, aes(Reference, fct_rev(Prediction), fill = pct)) +
  geom_tile(colour = "white", linewidth = 2) +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, 100*pct)), size = 5,
            fontface = "bold", colour = ifelse(cmt$pct > .5, "white", "grey20")) +
  scale_fill_gradient(low = "#E8F3F1", high = "#1D6F63", guide = "none") +
  labs(title = "LSA-only bagged neural network",
       subtitle = sprintf("Accuracy %.1f%% (95%% CI %.1f-%.1f%%) | AUC %.3f",
         100*E[[1]]$row$Accuracy, 100*E[[1]]$row$AccLower,
         100*E[[1]]$row$AccUpper, E[[1]]$row$AUC),
       x = "True label", y = "Predicted label"))
dev.off()

writeLines(capture.output({
  cat("MASTER MODEL COMPARISON\n"); cat(strrep("=",60),"\n\n"); print(master, row.names=FALSE)
  cat("\n\nLSA-only bagged net:\n"); print(E[[1]]$cm)
}), op("master_summary.txt"))
cat("\nDone.\n")
