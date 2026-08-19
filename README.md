# Detecting Deceptive Hotel Reviews

A neural classifier that separates genuine hotel reviews from paid fakes at **92% accuracy**,
built in R — and an ablation study that disproved the pipeline's own central design choice.

**[→ Read the full write-up](https://garlicgrape.github.io/fake-review-detection/)**

---

## The problem

Ott et al. (2011) commissioned 800 fake hotel reviews from Mechanical Turk workers and paired
them with 800 genuine TripAdvisor posts for the same 20 Chicago hotels. Because the deceptive
half was written to order, the labels are gold-standard rather than guessed — which makes this
one of the few review-fraud datasets where measured accuracy means something.

## Result

| Model | Representation | Accuracy | AUC |
|---|---|---:|---:|
| **Bagged neural network** | **LSA (180)** | **92.2%** | **0.973** |
| Neural network | LSA (180) | 91.6% | 0.971 |
| Bagged neural network | GloVe + LSA + stylometric (295) | 89.7% | 0.956 |
| Elastic-net logistic | GloVe + LSA + stylometric (295) | 89.1% | 0.963 |
| Random forest | raw bag-of-words (baseline) | 83.8% | — |

## What this project is actually about

The accuracy number is the least interesting part. Three things drove the work:

**1. The ablation contradicted the design.** The pipeline was built around GloVe embeddings.
Holding the split and classifier fixed and varying only the feature blocks showed the
embeddings *cost* about three points — every bit of the gain over bag-of-words came from LSA.
Corpus-trained embeddings need far more than 1,280 short documents, and averaging word vectors
destroys exactly the specific-word signal that gives deception away.

| Representation | Features | Accuracy |
|---|---:|---:|
| LSA only | 180 | 92.2% |
| LSA + stylometric | 195 | 91.6% |
| GloVe + LSA + stylometric | 295 | 89.4% |
| LSA + GloVe | 280 | 89.1% |
| Bag-of-words TF-IDF | 14,415 | 85.6% |
| GloVe only | 100 | 80.0% |

**2. No leakage.** The split happens before anything else. Vocabulary, IDF weights, the GloVe
vectors and the SVD basis are all estimated on the training 1,280 only.

**3. Uncertainty is reported, not hidden.** Hidden-layer width moves cross-validated AUC by
0.0025 against a resampling SD of 0.016 — so the "tuned" architecture is a coin toss among
equals, and the write-up says so. LIME's local R² runs 0.02–0.33, so the word attributions are
labelled as hypothesis-generating rather than a faithful decomposition.

## Explainability

LIME wraps the entire pipeline (raw text → features → network), so the attributed words are
the ones the deployed model reacted to. On a misclassified genuine review, the concrete
details — `window`, `bathroom`, `dusty` — correctly pulled toward *truthful* and were
outvoted, which is a more useful finding than any correct prediction.

## Run it

```bash
Rscript run_embedding_nnet_lime.R   # full pipeline: features, CV, evaluation, LIME  (~35 min)
Rscript ablation.R                  # feature-block ablation                          (~3 min)
Rscript lsa_only_model.R            # LSA-only model + master comparison              (~8 min)
Rscript export_model.R              # package a deployable model                      (~2 min)
```

Models cache to `outputs/_cache_*.rds`, so an interrupted run resumes. Seed fixed at 42.

### Scoring new reviews

```bash
Rscript score_reviews.R "We had a magical stay, the staff were amazing!"
#  P(deceptive) = 0.83  -> DECEPTIVE

Rscript score_reviews.R reviews.csv     # CSV with a `text` column
```

## Stack

R · `text2vec` (GloVe, TF-IDF, LSA) · `caret` · `nnet` / `avNNet` · `glmnet` · `ranger` ·
`lime` · `ggplot2`

## Data

Myle Ott, Yejin Choi, Claire Cardie, Jeffrey T. Hancock. *Finding Deceptive Opinion Spam by
Any Stretch of the Imagination.* ACL 2011. [Paper](https://myleott.com/op_spamACL2011.pdf)

## Limitations

The deceptive half was written by crowdworkers paid $1 with 30 minutes and no visit to the
hotel. The model has learned the tells of *that* writing task; a commercial review farm — or
an LLM — writes differently. The corpus is also perfectly balanced, while real review streams
are overwhelmingly genuine, so at a realistic base rate this specificity would produce far
more false accusations than the confusion matrix suggests.
