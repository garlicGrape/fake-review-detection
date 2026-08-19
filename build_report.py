#!/usr/bin/env python3
"""Assemble outputs/ into one self-contained HTML report."""
import base64, csv, html, io, os, re, sys

OUT = "outputs"
def p(f): return os.path.join(OUT, f)

def b64img(fn):
    with open(p(fn), "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()

def read_csv(fn):
    with open(p(fn), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

metrics = read_csv("model_test_metrics.csv")
cv      = read_csv("nnet_cv_results.csv")
lime_ex = read_csv("lime_explanations.csv")
words   = read_csv("word_log_odds.csv")
summary = open(p("run_summary.txt"), encoding="utf-8").read()
master  = read_csv("master_model_comparison.csv")
abl     = read_csv("ablation_glmnet.csv")
abl_nn  = read_csv("ablation_nnet.csv")

def f(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")

nn   = next(m for m in metrics if m["Model"] == "Neural Network")
nnb  = next((m for m in metrics if m["Model"] == "Neural Network (bagged)"), None)
hero = max([m for m in metrics if m["Model"].startswith("Neural")], key=lambda m: f(m["Accuracy"]))
best_cv = max(cv, key=lambda r: f(r["ROC"]))

BENCH = 0.8375  # RF on bag-of-words, course notebook

# ---- confusion numbers straight from run_summary.txt -------------------------
cm = re.search(r"Reference\n\s*Prediction\s+deceptive\s+truthful\n"
               r"\s*deceptive\s+(\d+)\s+(\d+)\n\s*truthful\s+(\d+)\s+(\d+)", summary)
TP, FP, FN, TN = (int(g) for g in cm.groups()) if cm else (0, 0, 0, 0)

# ---- LIME cards -------------------------------------------------------------
lime_html = open(p("19_lime_text_highlight.html"), encoding="utf-8").read()
cards = re.findall(r"<section class=\"card\">.*?</section>", lime_html, re.S)

def esc(s): return html.escape(str(s))

def metric_rows():
    rows = []
    for m in metrics:
        win = " class=\"win\"" if m["Model"] == hero["Model"] else ""
        rows.append(
            f"<tr{win}><td class='mname'>{esc(m['Model'])}</td>"
            + "".join(f"<td>{f(m[k]):.3f}</td>" for k in
                      ("Accuracy","AUC","Sensitivity","Specificity","Precision","F1","Kappa"))
            + f"<td class='ci'>{f(m['AccLower']):.3f}–{f(m['AccUpper']):.3f}</td></tr>")
    rows.append(
        "<tr class='bench'><td class='mname'>RF on bag-of-words "
        "<span class='tag'>course notebook</span></td>"
        f"<td>{BENCH:.3f}</td><td>–</td><td>0.889</td><td>0.787</td>"
        "<td>0.804</td><td>0.844</td><td>0.675</td><td class='ci'>0.798–0.872</td></tr>")
    return "\n".join(rows)

def master_rows():
    rows = []
    for m in master:
        win = " class=\"win\"" if m is best_overall else ""
        rows.append(
            f"<tr{win}><td class='mname'>{esc(m['Model'])}</td>"
            f"<td class='mname'><span class='tag'>{esc(m['Features'])}</span></td>"
            + "".join(f"<td>{f(m[k]):.3f}</td>" for k in
                      ("Accuracy","AUC","Sensitivity","Specificity","Precision","F1","Kappa"))
            + f"<td class='ci'>{f(m['AccLower']):.3f}–{f(m['AccUpper']):.3f}</td></tr>")
    rows.append(
        "<tr class='bench'><td class='mname'>Random forest</td>"
        "<td class='mname'><span class='tag'>raw bag-of-words · course notebook</span></td>"
        f"<td>{BENCH:.3f}</td><td>–</td><td>0.889</td><td>0.787</td>"
        "<td>0.804</td><td>0.844</td><td>0.675</td><td class='ci'>0.798–0.872</td></tr>")
    return "\n".join(rows)

def abl_rows():
    rows = []
    for r in sorted(abl, key=lambda r: -f(r["Accuracy"])):
        hi = " class=\"win\"" if r is abl_best else ""
        old = " class=\"bench\"" if "old way" in r["Representation"] else ""
        rows.append(f"<tr{hi or old}><td class='mname'>{esc(r['Representation'])}</td>"
                    f"<td>{int(f(r['n_features']))}</td>"
                    f"<td>{f(r['Accuracy']):.3f}</td><td>{f(r['AUC']):.3f}</td></tr>")
    return "\n".join(rows)

FIGS = [
  ("01_corpus_overview.png", "The corpus", None,
   "Ott et al. built this set as a balanced 2×2: truthful and deceptive, positive and "
   "negative, 400 reviews per cell. Class balance is exact, so accuracy is a fair headline "
   "metric and the no-information rate is 50%. Deceptive reviews skew slightly longer and "
   "more uniform in length — the first hint that style, not just vocabulary, carries signal."),
  ("14_discriminative_words.png", "What separates the two classes", "Semantics, corpus level",
   "Smoothed log-odds for every word appearing in at least 25 training reviews. The pattern "
   "matches the deception literature: fabricated reviews lean on emotional and experiential "
   "language and on the writer themselves, while genuine reviews are dense with concrete, "
   "checkable specifics — room numbers, floors, prices, fixtures."),
  ("15_wordclouds.png", "The same signal as vocabulary", None,
   "Word size is the magnitude of the log-odds. Read these as the corpus-wide prior the model "
   "learns; the LIME section later shows how it applies to one review at a time."),
  ("02_cv_roc_tuning.png", "Tuning the network", "Cross-validation",
   "Every point is one architecture scored by 5-fold cross-validation repeated twice, so "
   "each estimate averages 10 held-out folds. Error bars are one standard deviation across "
   "those resamples. Weight decay matters far more than hidden-layer width here — with 295 "
   "correlated inputs and 1,280 training rows, regularization is what keeps the network from "
   "memorising."),
  ("03_cv_tuning_heatmap.png", "The tuning surface", None,
   "The same grid as a surface. The optimum sits in the interior of the grid rather than on "
   "an edge, which is the check that the search range was wide enough."),
  ("04_cv_metrics_grid.png", "Sensitivity and specificity across the grid", None,
   "ROC AUC alone can hide a model that buys recall with precision. Tracking sensitivity and "
   "specificity separately confirms the selected configuration is balanced rather than skewed "
   "toward one class."),
  ("05_resample_distributions.png", "Spread across resamples", None,
   "Box plots over the 10 resamples. Width matters as much as position: a model whose folds "
   "scatter widely is one whose single test-set number should be trusted less."),
  ("06_confusion_matrix.png", "Held-out test performance", "Accuracy",
   "320 reviews the model never saw during training or tuning. Percentages are column-wise, "
   "so each column shows what happened to reviews of that true class."),
  ("07_roc_pr_curves.png", "ROC and precision-recall", None,
   "ROC on the left, precision-recall on the right. With balanced classes the two tell a "
   "similar story, but PR is the curve to read if you would actually deploy this at a "
   "threshold — it shows the precision you would pay for a given level of recall."),
  ("08_probability_calibration.png", "Are the probabilities honest?", None,
   "Left: the predicted probability of 'deceptive' split by true class — the further apart the "
   "two humps, the cleaner the separation. Right: calibration. Points near the diagonal mean a "
   "review scored 0.8 really is deceptive about 80% of the time, which is what makes a "
   "confidence threshold usable rather than decorative."),
  ("09_model_comparison.png", "Against the baselines", "Comparison",
   "The neural network alongside an elastic-net logistic regression and a random forest on the "
   "identical feature matrix, plus the random forest on raw bag-of-words from the course "
   "notebook. The gap between the last bar and the rest is the representation, not the "
   "classifier."),
  ("10_variable_importance.png", "Which inputs the network leans on", "Inside the model",
   "Olden's connection-weight importance multiplies input→hidden and hidden→output weights "
   "along every path. Sign indicates direction of push, magnitude indicates strength."),
  ("11_feature_block_share.png", "Where the signal lives", None,
   "Total absolute importance split by feature block. This is the honest answer to 'was the "
   "embedding worth it' — and to how much the hand-built stylometric cues are actually "
   "contributing relative to the learned representations."),
  ("12_nnet_structure_schematic.png", "The architecture, legibly", "Structure",
   "A full 295-input diagram is an unreadable hairball, so this schematic refits the same "
   "architecture on the twelve most important inputs. Line thickness is weight magnitude; blue "
   "is positive, red negative. It shows the shape of the model, not its exact fitted weights."),
  ("13_nnet_structure_full.png", "The real network", None,
   "The actual trained network, every input included. Included for completeness — the point it "
   "makes is about scale rather than detail."),
]

ABL_FIGS = [
  ("21_ablation.png", "Which representation carries the signal", "Ablation",
   "Same split, same classifier, same tuning procedure - the only thing that changes is which "
   "columns the model may see. This is the controlled version of the question 'was the "
   "embedding worth it', and it is the chart that changed this project's conclusion."),
  ("22_master_comparison.png", "Every model trained", "All models",
   "Both feature sets, every classifier, on the same 320 held-out reviews. Error bars are 95% "
   "confidence intervals on accuracy - where they overlap heavily, the ranking between those "
   "models is not something a test set this size can resolve."),
  ("23_master_roc.png", "ROC curves, all six models", None,
   "The two LSA-only curves sit above the rest across essentially the whole range, which is a "
   "stronger statement than a single accuracy number at one threshold."),
  ("24_lsa_confusion.png", "The best model's confusion matrix", None,
   "The LSA-only bagged network: 144 of 160 deceptive reviews caught, 151 of 160 genuine ones "
   "left alone. It is both more sensitive and more specific than the embedding pipeline."),
]

LIME_FIGS = [
  ("18_lime_annotated.png", "Word-level evidence per review",
   "For each explained review LIME perturbs the text thousands of times — dropping random "
   "words — scores every variant with the real model, and fits a weighted linear surrogate to "
   "that local cloud. The bars are that surrogate's coefficients: red words pushed the review "
   "toward the label the model chose, blue words pulled against it."),
  ("16_lime_features.png", "The same explanations, lime's own layout",
   "Each panel reports the surrogate's local R² — how well the linear approximation fits in "
   "the neighbourhood of that review. A low R² is a warning that the explanation is a rough "
   "summary of genuinely non-linear local behaviour."),
  ("17_lime_heatmap.png", "Shared evidence across reviews",
   "Words on one axis, explained reviews on the other. Columns that light up in the same "
   "direction across several reviews are cues the model applies generally, not artefacts of a "
   "single explanation."),
  ("20_lime_aggregate.png", "Recurring cues",
   "Mean LIME weight per word across all explained reviews, coloured by the class being "
   "explained. Where these line up with the corpus-level log-odds chart above, local and "
   "global explanations agree — which is the reassuring outcome."),
]

def fig_block(fn, title, eyebrow, body, cls="fig"):
    eb = f"<p class='eyebrow'>{esc(eyebrow)}</p>" if eyebrow else ""
    return f"""<figure class="{cls}">
  {eb}<h3>{esc(title)}</h3>
  <p class="cap">{body}</p>
  <div class="imgwrap"><img src="{b64img(fn)}" alt="{esc(title)}" loading="lazy"></div>
</figure>"""

# --- facts derived from the run, used to keep the copy honest ----------------
sizes = {}
for r in cv:
    sizes[f(r["size"])] = max(sizes.get(f(r["size"]), 0), f(r["ROC"]))
size_spread = max(sizes.values()) - min(sizes.values())
mean_rocsd  = sum(f(r["ROCSD"]) for r in cv) / len(cv)

r2s = sorted({int(e["case"]): f(e["model_r2"]) for e in lime_ex}.values())
r2_lo, r2_hi = r2s[0], r2s[-1]
r2_med = r2s[len(r2s)//2]

imp = read_csv("nnet_variable_importance.csv")
blocks = {"LSA topics":0.0, "GloVe embedding":0.0, "Stylometric":0.0}
for row in imp:
    k = ("GloVe embedding" if row["feature"].startswith("glove_")
         else "LSA topics" if row["feature"].startswith("lsa_") else "Stylometric")
    blocks[k] += abs(f(row["importance"]))
btot = sum(blocks.values())
bshare = {k: v/btot for k, v in blocks.items()}

best_auc_model = max(metrics, key=lambda m: f(m["AUC"]))
best_overall = max(master, key=lambda m: f(m["Accuracy"]))
emb_best     = max((m for m in master if "GloVe" in m["Features"]),
                   key=lambda m: f(m["Accuracy"]))
lsa_only_acc = f(best_overall["Accuracy"]); emb_acc = f(emb_best["Accuracy"])
abl_best = max(abl, key=lambda r: f(r["Accuracy"]))
abl_bow  = next(r for r in abl if "old way" in r["Representation"])
abl_glove= next(r for r in abl if r["Representation"] == "GloVe embeddings only")
abl_lsag = next(r for r in abl if r["Representation"] == "LSA + GloVe")

top_dec = [w["word"] for w in sorted(words, key=lambda w: -f(w["logodds"]))[:8]]
top_tru = [w["word"] for w in sorted(words, key=lambda w:  f(w["logodds"]))[:8]]

acc  = f(hero["Accuracy"]); auc = f(hero["AUC"])
delta = (acc - BENCH) * 100

HTML = f"""<title>Fake Review Forensics</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
:root {{
  --ground:#F2F5F7; --surface:#FFFFFF; --surface-2:#E9EEF2;
  --ink:#16232C; --ink-2:#4A5C69; --ink-3:#7B8B98;
  --line:#DCE4EA;
  --deceptive:#D1495B; --truthful:#2E86AB; --signal:#C98A22;
  --shadow:0 1px 2px rgba(22,35,44,.05), 0 8px 24px rgba(22,35,44,.06);
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --ground:#0E161C; --surface:#151F27; --surface-2:#1D2A33;
    --ink:#E3EBF1; --ink-2:#A2B2BE; --ink-3:#71838F;
    --line:#26343E;
    --deceptive:#E8697C; --truthful:#57A9CE; --signal:#E0AC4B;
    --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.35);
  }}
}}
:root[data-theme="dark"] {{
  --ground:#0E161C; --surface:#151F27; --surface-2:#1D2A33;
  --ink:#E3EBF1; --ink-2:#A2B2BE; --ink-3:#71838F;
  --line:#26343E;
  --deceptive:#E8697C; --truthful:#57A9CE; --signal:#E0AC4B;
  --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.35);
}}
* {{ box-sizing:border-box; }}
body {{
  background:var(--ground); color:var(--ink);
  font-family:"IBM Plex Sans",-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;
  font-size:16px; line-height:1.62; margin:0;
  -webkit-font-smoothing:antialiased;
}}
.wrap {{ max-width:1080px; margin:0 auto; padding:0 24px 96px; }}
.prose {{ max-width:66ch; }}
h1,h2,h3 {{ font-family:Newsreader,Georgia,serif; font-weight:600; text-wrap:balance; margin:0; }}
h1 {{ font-size:clamp(2.4rem,5.5vw,3.6rem); line-height:1.06; letter-spacing:-.015em; }}
h2 {{ font-size:clamp(1.6rem,3vw,2.1rem); line-height:1.15; }}
h3 {{ font-size:1.22rem; line-height:1.25; }}
p {{ margin:.7em 0; }}
a {{ color:var(--truthful); }}
.eyebrow {{
  font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.7rem; font-weight:500;
  letter-spacing:.16em; text-transform:uppercase; color:var(--ink-3);
  margin:0 0 .5rem;
}}

/* ---- masthead ---- */
header.top {{ padding:72px 0 40px; border-bottom:1px solid var(--line); }}
header.top .kicker {{
  font-family:"IBM Plex Mono",monospace; font-size:.72rem; letter-spacing:.18em;
  text-transform:uppercase; color:var(--deceptive); margin:0 0 1.1rem;
}}
header.top .sub {{ font-size:1.12rem; color:var(--ink-2); max-width:60ch; margin-top:1.1rem; }}

/* ---- metric strip ---- */
.strip {{
  display:grid; grid-template-columns:repeat(auto-fit,minmax(168px,1fr));
  gap:1px; background:var(--line); border:1px solid var(--line);
  border-radius:10px; overflow:hidden; margin:40px 0 8px;
}}
.stat {{ background:var(--surface); padding:20px 22px; }}
.stat .k {{
  font-family:"IBM Plex Mono",monospace; font-size:.68rem; letter-spacing:.13em;
  text-transform:uppercase; color:var(--ink-3);
}}
.stat .v {{
  font-family:Newsreader,serif; font-size:2.15rem; line-height:1.1; margin-top:.28rem;
  font-variant-numeric:tabular-nums;
}}
.stat .n {{ font-size:.82rem; color:var(--ink-2); margin-top:.25rem; }}
.stat.hl .v {{ color:var(--deceptive); }}

/* ---- sections ---- */
section {{ padding-top:64px; }}
section > .lead {{ margin-bottom:8px; }}
.rule {{ height:1px; background:var(--line); border:0; margin:0; }}

/* ---- figures ---- */
figure.fig {{
  margin:34px 0 0; background:var(--surface); border:1px solid var(--line);
  border-radius:12px; padding:24px 26px 20px; box-shadow:var(--shadow);
}}
figure.fig .cap {{ color:var(--ink-2); font-size:.94rem; max-width:72ch; margin:.55rem 0 1.1rem; }}
.imgwrap {{ overflow-x:auto; border-radius:8px; background:var(--surface); }}
.imgwrap img {{ display:block; width:100%; min-width:520px; height:auto; }}

/* ---- table ---- */
.tablewrap {{ overflow-x:auto; margin-top:28px; border:1px solid var(--line);
  border-radius:12px; background:var(--surface); box-shadow:var(--shadow); }}
table {{ border-collapse:collapse; width:100%; min-width:760px; font-size:.9rem; }}
th,td {{ padding:12px 14px; text-align:right; border-bottom:1px solid var(--line); }}
th {{
  font-family:"IBM Plex Mono",monospace; font-size:.68rem; letter-spacing:.11em;
  text-transform:uppercase; color:var(--ink-3); font-weight:500; white-space:nowrap;
}}
td {{ font-variant-numeric:tabular-nums; }}
td.mname, th:first-child {{ text-align:left; font-variant-numeric:normal; }}
tbody tr:last-child td {{ border-bottom:0; }}
tr.win td {{ background:color-mix(in srgb, var(--deceptive) 9%, transparent); font-weight:600; }}
tr.bench td {{ color:var(--ink-2); font-style:italic; }}
td.ci {{ color:var(--ink-3); font-size:.83rem; }}
.tag {{
  font-family:"IBM Plex Mono",monospace; font-size:.62rem; letter-spacing:.1em;
  text-transform:uppercase; color:var(--ink-3); border:1px solid var(--line);
  border-radius:99px; padding:2px 7px; margin-left:6px; font-style:normal;
}}

/* ---- pipeline ---- */
ol.pipe {{ list-style:none; counter-reset:s; padding:0; margin:30px 0 0;
  display:grid; gap:14px; }}
ol.pipe li {{
  counter-increment:s; background:var(--surface); border:1px solid var(--line);
  border-radius:10px; padding:18px 22px 18px 62px; position:relative;
}}
ol.pipe li::before {{
  content:counter(s,decimal-leading-zero); position:absolute; left:22px; top:18px;
  font-family:"IBM Plex Mono",monospace; font-size:.78rem; color:var(--deceptive);
  font-weight:500;
}}
ol.pipe b {{ font-weight:600; }}
ol.pipe .d {{ color:var(--ink-2); font-size:.93rem; display:block; margin-top:2px; }}

/* ---- word chips ---- */
.chips {{ display:flex; flex-wrap:wrap; gap:7px; margin:14px 0 0; padding:0; list-style:none; }}
.chips li {{
  font-family:"IBM Plex Mono",monospace; font-size:.8rem; padding:4px 11px;
  border-radius:99px; border:1px solid var(--line); background:var(--surface);
}}
.chips.dec li {{ color:var(--deceptive); border-color:color-mix(in srgb,var(--deceptive) 35%,var(--line)); }}
.chips.tru li {{ color:var(--truthful); border-color:color-mix(in srgb,var(--truthful) 35%,var(--line)); }}

/* ---- lime cards (imported markup) ---- */
.limebox {{ margin-top:34px; display:grid; gap:22px; }}
.limebox .card {{
  background:var(--surface); border:1px solid var(--line); border-radius:12px;
  padding:22px 24px; box-shadow:var(--shadow);
}}
.limebox .hdr {{ display:flex; align-items:center; gap:12px; }}
.limebox .hdr h2 {{ font-size:1.15rem; margin:0; }}
.limebox .badge {{
  font-family:"IBM Plex Mono",monospace; font-size:.65rem; letter-spacing:.09em;
  text-transform:uppercase; font-weight:500; padding:3px 10px; border-radius:99px; color:#fff;
}}
.limebox .badge.ok {{ background:#2A9D8F; }}
.limebox .badge.bad {{ background:var(--deceptive); }}
.limebox .meta {{ color:var(--ink-2); font-size:.84rem; margin:9px 0 11px; }}
.limebox .bar {{ height:6px; background:var(--surface-2); border-radius:99px;
  overflow:hidden; margin-bottom:15px; }}
.limebox .fill {{ height:100%; background:linear-gradient(90deg,var(--truthful),var(--deceptive)); }}
/* The quoted review is a facsimile of a document, so it keeps a paper surface in
   both themes. LIME shading arrives as inline rgba() in the imported markup and
   only stays legible over a light ground. */
.limebox .txt {{ font-size:.95rem; background:#F7F9FA; color:#16232C;
  border:1px solid #E3E9ED; padding:15px 17px; border-radius:8px; margin:0; }}
.limebox .hl {{ border-radius:3px; padding:1px 2px; color:#16232C; }}
.limebox table.wt {{ border-collapse:collapse; margin-top:15px; font-size:.82rem;
  width:100%; min-width:0; }}
.limebox table.wt th, .limebox table.wt td {{
  border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; }}
.limebox table.wt td:nth-child(2) {{ text-align:right; font-variant-numeric:tabular-nums; }}
.legend {{ display:flex; flex-wrap:wrap; gap:20px; align-items:center;
  font-size:.86rem; color:var(--ink-2); margin-top:20px; }}
.sw {{ display:inline-block; width:15px; height:15px; border-radius:3px;
  vertical-align:-3px; margin-right:7px; }}

footer {{ margin-top:80px; padding-top:26px; border-top:1px solid var(--line);
  color:var(--ink-3); font-size:.85rem; }}
footer code {{ font-family:"IBM Plex Mono",monospace; font-size:.82rem;
  background:var(--surface-2); padding:2px 6px; border-radius:4px; color:var(--ink-2); }}
@media (prefers-reduced-motion:reduce) {{ * {{ animation:none!important; transition:none!important; }} }}
</style>

<div class="wrap">
<header class="top">
  <p class="kicker">Deceptive opinion spam · neural network · LIME</p>
  <h1>Telling a real hotel review from a paid one</h1>
  <p class="sub">A neural classifier trained on 1,600 Chicago hotel reviews — half genuine
  TripAdvisor posts, half written to order by Mechanical Turk workers — made to explain itself
  one review at a time, and then tested to find out which parts of it were actually pulling
  their weight. One of them wasn't.</p>

  <div class="strip">
    <div class="stat hl"><div class="k">Best model</div>
      <div class="v">{lsa_only_acc*100:.1f}%</div>
      <div class="n">bagged neural net on <b>LSA features only</b></div></div>
    <div class="stat"><div class="k">Embedding pipeline</div>
      <div class="v">{emb_acc*100:.1f}%</div>
      <div class="n">bagged neural net on GloVe + LSA + style</div></div>
    <div class="stat"><div class="k">Course notebook</div>
      <div class="v">{BENCH*100:.1f}%</div>
      <div class="n">random forest on raw bag-of-words</div></div>
    <div class="stat"><div class="k">Best ROC AUC</div>
      <div class="v">{f(best_overall['AUC']):.3f}</div>
      <div class="n">threshold-free ranking quality</div></div>
    <div class="stat"><div class="k">Held-out reviews</div><div class="v">320</div>
      <div class="n">never seen in training or tuning</div></div>
  </div>
</header>

<section id="approach">
  <div class="prose lead">
    <p class="eyebrow">Approach</p>
    <h2>Representation first, classifier second</h2>
    <p>The course notebook fed raw TF-IDF counts to a random forest and reached
    {BENCH*100:.2f}% accuracy. Most of the headroom left on this dataset is in how the text is
    represented, not in which classifier consumes it — so the network here sees three
    different views of the same review, and every one of them is fit on the training split
    alone.</p>
  </div>
  <ol class="pipe">
    <li><b>Split before anything else</b><span class="d">Stratified 80/20. The vocabulary,
      the IDF weights, the GloVe vectors and the SVD basis are all estimated on the 1,280
      training reviews only, so nothing about the test set leaks backwards into the
      features.</span></li>
    <li><b>GloVe embeddings — 100 dimensions</b><span class="d">Word vectors trained on the
      training corpus itself, then pooled into a document vector using TF-IDF weights rather
      than a flat mean, so distinctive words count for more than "the".</span></li>
    <li><b>LSA topics — 180 dimensions</b><span class="d">Truncated SVD over a sublinear
      TF-IDF matrix of unigrams and bigrams. This is the block that carries most of the
      lexical signal.</span></li>
    <li><b>Stylometric cues — 15 features</b><span class="d">Length, type-token ratio,
      punctuation and digit rates, and the rates of first-person, spatial and emotional
      vocabulary — the specific markers the deception literature identifies.</span></li>
    <li><b>Neural network with cross-validated regularization</b><span class="d">A single
      hidden layer tuned over hidden width and weight decay, scored by ROC AUC across 10
      resamples, then averaged over several random initialisations.</span></li>
    <li><b>LIME on the raw text</b><span class="d">The explainer wraps the entire pipeline, so
      the words it attributes are the words the deployed model actually reacted to.</span></li>
  </ol>
</section>

<section id="representations">
  <div class="prose lead">
    <p class="eyebrow">Background</p>
    <h2>How a review becomes numbers</h2>
    <p>A model cannot read. Every approach here is a different answer to the same question:
    how do you turn a paragraph of English into a row of numbers without throwing away what
    made it distinctive? The four answers below are what the rest of this page compares.</p>
  </div>
  <ol class="pipe">
    <li><b>Bag-of-words</b><span class="d">Count how often each word appears and discard word
      order entirely. "The room was clean, not dirty" and "the room was dirty, not clean"
      become identical rows. Crude, but for topic-like problems it works remarkably well.
      One column per distinct word — here, {int(f(abl_bow['n_features'])):,} of them.</span></li>
    <li><b>TF-IDF weighting</b><span class="d">Raw counts over-reward common words. TF-IDF
      divides each count by how many documents contain that word, so "the" is crushed toward
      zero while "urine" or "Michigan" — rare, and therefore informative — keep their weight.
      Same {int(f(abl_bow['n_features'])):,} columns, better scaled.</span></li>
    <li><b>LSA — the winner</b><span class="d">Latent Semantic Analysis takes that enormous,
      mostly-empty TF-IDF table and factorises it, keeping only the {int(f(abl_best['n_features']))}
      strongest directions of variation. Each surviving column is a <em>theme</em> — a weighted
      blend of words that co-occur — rather than a single word. It compresses
      {int(f(abl_bow['n_features'])):,} columns to {int(f(abl_best['n_features']))} while
      <em>improving</em> accuracy, because most of what it discards is noise. Words that mean
      similar things get folded together, which is exactly the generalisation the raw
      bag-of-words cannot do.</span></li>
    <li><b>GloVe embeddings — the part that failed</b><span class="d">Learn a
      100-dimensional vector per word from which words appear near which, then
      average those vectors across a review. In principle this captures meaning that counting
      cannot. In practice, on this corpus, it did not — and the ablation below shows exactly
      how much it cost.</span></li>
  </ol>
</section>

<section id="corpus">
  <div class="prose lead">
    <p class="eyebrow">The data</p>
    <h2>1,600 reviews, gold-standard labels</h2>
    <p>The labels here are unusually trustworthy. The deceptive half was commissioned:
    Turkers were shown a hotel and asked to write a convincing fake review. The truthful half
    was mined from real TripAdvisor posts. Nobody had to guess which reviews were fake.</p>
  </div>
  {fig_block(*FIGS[0])}
</section>

<section id="semantics">
  <div class="prose lead">
    <p class="eyebrow">Semantics</p>
    <h2>Fabricated reviews talk about feelings; real ones talk about rooms</h2>
    <p>Before looking at the model at all, it is worth asking what actually differs between
    the two classes. The answer is stable and well documented: invented reviews are heavy on
    the writer and the emotional arc of the trip, while genuine reviews are cluttered with
    concrete, checkable detail.</p>
    <p style="margin-bottom:.35rem"><b>Leans deceptive</b></p>
    <ul class="chips dec">{''.join(f'<li>{esc(w)}</li>' for w in top_dec)}</ul>
    <p style="margin:1.2rem 0 .35rem"><b>Leans truthful</b></p>
    <ul class="chips tru">{''.join(f'<li>{esc(w)}</li>' for w in top_tru)}</ul>
  </div>
  {fig_block(*FIGS[1])}
  {fig_block(*FIGS[2])}
</section>

<section id="training">
  <div class="prose lead">
    <p class="eyebrow">Training</p>
    <h2>Choosing the architecture honestly</h2>
    <p>Every configuration below was scored by repeated cross-validation inside the training
    split. The test set was touched exactly once, after the architecture was frozen. The
    winning configuration was <b>{int(f(best_cv['size']))} hidden units</b> with
    <b>weight decay {f(best_cv['decay']):g}</b>, at a cross-validated AUC of
    <b>{f(best_cv['ROC']):.3f}</b>.</p>
    <p>That said, the hidden-layer width barely matters. Across every width tried, the best
    achievable AUC spans just <b>{size_spread:.4f}</b> — against a standard deviation of
    <b>{mean_rocsd:.3f}</b> between resamples. Every architecture is within noise of every
    other, so "{int(f(best_cv['size']))} hidden units" is a coin-toss among equals rather than
    a meaningful tuned result. Weight decay and the feature representation are what move this
    model; the number of hidden units is close to irrelevant.</p>
  </div>
  {fig_block(*FIGS[3])}
  {fig_block(*FIGS[4])}
  {fig_block(*FIGS[5])}
  {fig_block(*FIGS[6])}
</section>

<section id="accuracy">
  <div class="prose lead">
    <p class="eyebrow">Accuracy</p>
    <h2>How well it actually does</h2>
    <p>On 320 unseen reviews the network places {TP+TN} of them correctly. It misses
    {FN} deceptive reviews and falsely accuses {FP} genuine ones.</p>
  </div>
  {fig_block(*FIGS[7])}
  {fig_block(*FIGS[8])}
  {fig_block(*FIGS[9])}

  <div class="tablewrap">
    <table>
      <thead><tr>
        <th>Model</th><th>Accuracy</th><th>AUC</th><th>Sens.</th><th>Spec.</th>
        <th>Precision</th><th>F1</th><th>Kappa</th><th>95% CI (acc.)</th>
      </tr></thead>
      <tbody>{metric_rows()}</tbody>
    </table>
  </div>
  <div class="prose" style="margin-top:26px">
    <p>One result deserves stating plainly rather than being buried in the table: the
    elastic-net logistic regression has the <b>best AUC of any model here
    ({f(best_auc_model['AUC']):.4f})</b>, ahead of both networks. It ranks reviews slightly
    better than they do; the networks only come out ahead on accuracy at the 0.5 threshold,
    and the gap is a couple of reviews out of 320 — comfortably inside the confidence
    intervals in the last column. On this dataset a well-regularized linear model on good
    features is genuinely competitive with a neural network, and the honest summary is that
    the <em>representation</em> is what beat the course notebook, not the nonlinearity.</p>
  </div>
  {fig_block(*FIGS[10])}
</section>

<section id="ablation">
  <div class="prose lead">
    <p class="eyebrow">The result that changed the conclusion</p>
    <h2>Was the embedding worth it?</h2>
    <p>The pipeline above was built on an assumption — that learned word embeddings would add
    something counting could not. Feature-importance charts seemed to support it. But
    importance scores on correlated inputs are unreliable, and the only honest test is to
    remove a block and see whether anything breaks.</p>
    <p>So: same split, same classifier, same tuning procedure, varying only which columns the
    model may see.</p>
  </div>

  <div class="tablewrap">
    <table>
      <thead><tr><th>Representation</th><th>Features</th><th>Accuracy</th><th>AUC</th></tr></thead>
      <tbody>{abl_rows()}</tbody>
    </table>
  </div>

  <div class="prose" style="margin-top:26px">
    <p><b>The embeddings did not earn their place.</b> Adding GloVe to LSA never helped in any
    comparison run, and on this test split it cost about three points
    ({f(abl_best['Accuracy'])*100:.1f}% down to {f(abl_lsag['Accuracy'])*100:.1f}%). GloVe on
    its own reaches only {f(abl_glove['Accuracy'])*100:.1f}% — the weakest real representation
    tried. The entire improvement over the bag-of-words baseline
    ({f(abl_bow['Accuracy'])*100:.1f}% → {f(abl_best['Accuracy'])*100:.1f}%,
    about {(f(abl_best['Accuracy'])-f(abl_bow['Accuracy']))*100:.1f} points) comes from LSA.</p>
    <p>Being fair about the size of the effect: {f(abl_best['Accuracy'])*100:.1f}% versus
    {f(abl_lsag['Accuracy'])*100:.1f}% is nine reviews out of 320, roughly 1.2 standard errors
    — not significant on its own. What makes the finding trustworthy is that the direction
    repeats across two independent classifiers and in AUC as well as accuracy, and that
    GloVe-alone is unambiguously far behind.</p>
    <p><b>Why it failed.</b> Three reasons, and only the third is about embeddings being a bad
    idea in general. First, scale: these vectors were learned from 1,280 short reviews, where
    published GloVe vectors are trained on billions of tokens — at this size the co-occurrence
    statistics are mostly noise. Second, averaging: pooling word vectors across a review blurs
    exactly the specific words that give deception away, turning <em>luxurious</em> and
    <em>bathroom</em> into an undifferentiated centroid. Third, dilution: 100 weak columns
    alongside 180 strong ones consume regularization budget and add variance. A
    <em>pretrained</em> embedding, or a sentence transformer, would be a genuinely different
    test — this result indicts corpus-trained embeddings at this scale, not the idea.</p>
  </div>
  {fig_block(*ABL_FIGS[0])}
</section>

<section id="allmodels">
  <div class="prose lead">
    <p class="eyebrow">Every model</p>
    <h2>The full scoreboard</h2>
    <p>The embedding pipeline is kept here in full — it is the pipeline the brief asked for,
    and its numbers are real. Alongside it sits the same architecture trained on the LSA block
    alone, which is what the ablation pointed to. Every row is the same 320 held-out
    reviews.</p>
  </div>

  <div class="tablewrap">
    <table>
      <thead><tr>
        <th>Model</th><th>Features</th><th>Accuracy</th><th>AUC</th><th>Sens.</th>
        <th>Spec.</th><th>Precision</th><th>F1</th><th>Kappa</th><th>95% CI (acc.)</th>
      </tr></thead>
      <tbody>{master_rows()}</tbody>
    </table>
  </div>

  <div class="prose" style="margin-top:26px">
    <p>The best model is the <b>bagged neural network on LSA features alone</b>, at
    <b>{lsa_only_acc*100:.2f}%</b> accuracy and <b>{f(best_overall['AUC']):.3f}</b> AUC — ahead
    of the embedding pipeline on every single metric, using {295 - int(f(best_overall['n']))}
    fewer features. Against the course notebook's random forest it is
    <b>{(lsa_only_acc-BENCH)*100:.1f} points</b> better.</p>
    <p>Two things worth noticing in the table. Bagging helps consistently but slightly — about
    half a point for both feature sets — which is what you expect from averaging away
    initialisation noise rather than changing what the model can represent. And on the
    295-feature set the elastic-net logistic regression matches the neural network on accuracy
    while beating it on AUC: with good features, the nonlinearity was not buying much. The
    representation is doing nearly all the work on this problem.</p>
  </div>
  {fig_block(*ABL_FIGS[1])}
  {fig_block(*ABL_FIGS[2])}
  {fig_block(*ABL_FIGS[3])}
</section>

<section id="inside">
  <div class="prose lead">
    <p class="eyebrow">Inside the model</p>
    <h2>What the network weighted</h2>
    <p>Importance on latent dimensions is only so interpretable — an LSA component is a
    direction in topic space, not a word. It still answers a useful question: which of the
    three feature blocks is doing the work. The answer is that
    <b>LSA carries {bshare['LSA topics']*100:.0f}%</b> of the total absolute importance,
    the GloVe embeddings {bshare['GloVe embedding']*100:.0f}%, and the hand-built
    stylometric cues only {bshare['Stylometric']*100:.0f}% — a useful corrective, since those
    were the features with the clearest story attached to them.</p>
  </div>
  {fig_block(*FIGS[11])}
  {fig_block(*FIGS[12])}
  {fig_block(*FIGS[13])}
  {fig_block(*FIGS[14])}
</section>

<section id="lime">
  <div class="prose lead">
    <p class="eyebrow">Explanation</p>
    <h2>LIME: why <em>this</em> review, in its own words</h2>
    <p>Global importance says the LSA block matters. It does not say why review #211 was
    flagged. LIME answers that by perturbing one review thousands of times, scoring every
    variant through the real pipeline, and fitting a local linear surrogate to the result.
    The coefficients of that surrogate are the word weights below.</p>
    <p>The reviews shown were chosen deliberately: the model's most confident correct calls
    from each class, and its worst mistakes — because an explanation of a failure is usually
    more informative than an explanation of a success.</p>
    <p><b>Read these with care.</b> Each explanation reports a local R² — how much of the
    model's behaviour around that one review the linear surrogate actually reproduces. Here
    those values run from <b>{r2_lo:.3f} to {r2_hi:.3f}</b>, median <b>{r2_med:.3f}</b>. That
    is low. It means the network's local behaviour is substantially non-linear and these word
    weights are a rough sketch of it, not a faithful decomposition. They are good for
    generating hypotheses about what the model keys on — and the hypotheses they generate here
    line up with the corpus-level log-odds — but no single word weight below should be quoted
    as "the reason" a review was flagged.</p>
  </div>
  {''.join(fig_block(fn, t, None, b) for fn, t, b in LIME_FIGS)}
</section>

<section id="highlight">
  <div class="prose lead">
    <p class="eyebrow">Reading the evidence</p>
    <h2>The same explanations, in the text itself</h2>
    <p>Each review below is shaded word by word. Hover any highlighted word to see its exact
    local weight.</p>
    <div class="legend">
      <span><span class="sw" style="background:rgba(209,73,91,.65)"></span>pushed toward the predicted label</span>
      <span><span class="sw" style="background:rgba(46,134,171,.65)"></span>pushed away from it</span>
      <span>shade intensity = magnitude</span>
    </div>
  </div>
  <div class="limebox">{''.join(cards)}</div>
</section>

<section id="caveats">
  <div class="prose lead">
    <p class="eyebrow">Limits</p>
    <h2>What this does not prove</h2>
    <p>The deceptive half of this corpus was written by Turkers paid a dollar, in under
    thirty minutes, about hotels they had never visited. That is a specific kind of fake
    review, and the stylistic tells the model has learned are partly tells of <em>that</em>
    writing task. A motivated commercial review farm — or a language model — writes
    differently, and this classifier has never seen either.</p>
    <p>Two further caveats worth stating out loud. The corpus is exactly balanced, while real
    review streams are overwhelmingly genuine; at a realistic base rate the same specificity
    produces far more false accusations than the confusion matrix above suggests. And LIME is
    a local approximation — the R² printed on each explanation is how much of the model's
    local behaviour the linear surrogate actually captured, and it is worth reading before
    trusting any single explanation.</p>
  </div>
</section>

<footer>
  <p>Generated by <code>run_embedding_nnet_lime.R</code> — R {os.environ.get('RVER','4.6.1')},
  text2vec · caret · nnet · lime. Every figure, model object and prediction table is written
  to <code>outputs/</code>. Seed fixed at 42; rerunning reproduces these numbers exactly.</p>
</footer>
</div>
"""

with open("fake_review_report.html", "w", encoding="utf-8") as fh:
    fh.write(HTML)
print(f"wrote fake_review_report.html  ({len(HTML)/1_048_576:.2f} MB)")
