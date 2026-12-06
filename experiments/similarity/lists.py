"""Title lists for the similarity experiment (stdlib only). Run from the repo root.

usage: python3 experiments/similarity/lists.py OUT_DIR
Writes OUT_DIR/candidates.txt: the stand-in pool before gating: assets/defaults.txt plus the
`ok` rows of assets/topic-eval.tsv from sources site-title, tech and control (page-title-like;
site-concept rows are short names, not titles), deduplicated (case-insensitive), in that order.
(The pool is these candidates that pass the topic gate: see sim.py.)
Writes OUT_DIR/bad.txt: the `bad` rows of the test split (140).
Writes OUT_DIR/queries.txt: bad.txt, the sanity queries (experiments/similarity/sanity.tsv
column 1), then demo.txt (example bad titles in the style of the request): the titles whose
embeddings are computed per build (native and wasm)."""
import os
import sys

out = sys.argv[1]
rows = [l.rstrip("\n").split("\t") for l in open("assets/topic-eval.tsv") if not l.startswith("#") and not l.startswith("label\t")]
seen, cands = set(), []
for t in [l.strip() for l in open("assets/defaults.txt") if l.strip() and not l.startswith("#")] + [
    r[4] for r in rows if r[0] == "ok" and r[2] in ("site-title", "tech", "control")
]:
    if t.lower() not in seen:
        seen.add(t.lower())
        cands.append(t)
bad = [r[4] for r in rows if r[0] == "bad" and r[1] == "test"]
here = os.path.dirname(os.path.abspath(__file__))
sanity = [l.rstrip("\n").split("\t")[0] for l in open(os.path.join(here, "sanity.tsv")) if l.strip() and not l.startswith("#")]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "candidates.txt"), "w").write("\n".join(cands) + "\n")
open(os.path.join(out, "bad.txt"), "w").write("\n".join(bad) + "\n")
demo = [l.strip() for l in open(os.path.join(here, "demo.txt")) if l.strip()]
open(os.path.join(out, "queries.txt"), "w").write("\n".join(bad + sanity + demo) + "\n")
print(len(cands), "candidates,", len(bad), "bad,", len(sanity), "sanity queries")
