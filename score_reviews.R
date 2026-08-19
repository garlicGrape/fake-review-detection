# Score any hotel review as truthful or deceptive.
#   Rscript score_reviews.R "review text here"       # score text from the command line
#   Rscript score_reviews.R reviews.csv              # or a CSV with a `text` column
suppressPackageStartupMessages({ library(text2vec); library(caret); library(nnet) })

d <- readRDS("fake_review_detector.rds")
cat(sprintf("Detector: %.1f%% test accuracy, AUC %.3f\n\n", 100*d$test_accuracy, d$test_auc))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) stop("Give me a review in quotes, or a CSV path with a `text` column.")

texts <- if (file.exists(args[1])) {
  x <- read.csv(args[1], stringsAsFactors = FALSE)
  if (!"text" %in% names(x)) stop("CSV needs a column called `text`.")
  x$text
} else args

probs <- predict(d$model, d$featurise(texts), type = "prob")
out <- data.frame(prob_deceptive = round(probs$deceptive, 4),
                  verdict = ifelse(probs$deceptive > .5, "DECEPTIVE", "truthful"),
                  text = substr(texts, 1, 90))
print(out, row.names = FALSE, right = FALSE)
if (file.exists(args[1])) {
  write.csv(data.frame(text = texts, prob_deceptive = probs$deceptive,
                       verdict = out$verdict), "scored_reviews.csv", row.names = FALSE)
  cat("\nFull results written to scored_reviews.csv\n")
}
