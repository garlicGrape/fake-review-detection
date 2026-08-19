#!/usr/bin/env python3
"""Split the self-contained report into a static site with external assets."""
import base64, hashlib, os, re, shutil

SRC, SITE = "fake_review_report.html", "docs"  # /docs is what GitHub Pages can serve
ASSETS = os.path.join(SITE, "assets")
os.makedirs(ASSETS, exist_ok=True)

html = open(SRC, encoding="utf-8").read()
seen, n = {}, 0

def swap(m):
    global n
    raw = base64.b64decode(m.group(1))
    h = hashlib.sha1(raw).hexdigest()[:10]
    if h not in seen:
        fn = f"fig-{h}.png"
        open(os.path.join(ASSETS, fn), "wb").write(raw)
        seen[h] = fn
        n += 1
    return f'src="assets/{seen[h]}"'

html = re.sub(r'src="data:image/png;base64,([A-Za-z0-9+/=]+)"', swap, html)

# GitHub Pages serves a bare fragment fine, but a real page needs a proper shell.
head_open = html.find("<title>")
head_close = html.find("</style>") + len("</style>")
head, body = html[head_open:head_close], html[head_close:]
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Detecting deceptive hotel reviews with neural networks and LIME - an ML case study in R.">
<meta property="og:title" content="Fake Review Forensics">
<meta property="og:description" content="A neural classifier that detects paid fake hotel reviews at 92% accuracy - and the ablation that disproved its own design.">
<meta property="og:type" content="article">
{head}
<style>
  html {{ scroll-behavior:smooth; }}
  @media (prefers-reduced-motion:reduce) {{ html {{ scroll-behavior:auto; }} }}
</style>
</head>
<body>
{body}
</body>
</html>"""
open(os.path.join(SITE, "index.html"), "w", encoding="utf-8").write(page)
open(os.path.join(SITE, ".nojekyll"), "w").close()

size = sum(os.path.getsize(os.path.join(ASSETS, f)) for f in os.listdir(ASSETS))
print(f"docs/index.html  {len(page)/1024:.0f} KB of HTML")
print(f"docs/assets/     {n} images, {size/1048576:.1f} MB total")
