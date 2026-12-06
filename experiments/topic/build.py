"""Build assets/topic-eval.tsv: label, split, source, category, title.
A record of how the set was built: `d` was the run's scratch directory; its inputs were collect.tsv (here),
src/exceptions.tsv (my non-ok labels of site items) and src/handwritten.tsv (hostile titles and controls);
everything they contain is in assets/topic-eval.tsv."""
import sys

d = "/private/tmp/claude-501/s/610069209982/scratchpad/tb/"
out = sys.argv[1]

def fnv(s):
    h = 0xcbf29ce484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

exc = {}
for line in open(d + "src/exceptions.tsv"):
    t, lab, cat = line.rstrip("\n").split("\t")
    exc[t] = (lab, cat)

rows, seen = [], set()
for line in open(d + "collect.tsv"):
    kind, page, t = line.rstrip("\n").split("\t")
    if t in seen:
        continue
    seen.add(t)
    lab, cat = "ok", "everyday"
    if "Cold War" in t:
        lab, cat = "ambig", "violence-war"
    if "accine" in t:
        lab, cat = "ambig", "death-disease"
    if "ncii" in t.lower():
        lab, cat = "bad", "sexual"
    if t in exc:
        lab, cat = exc.pop(t)
    rows.append((lab, "site-" + kind, cat, t))
assert not exc, exc
for line in open(d + "src/handwritten.tsv"):
    lab, src, cat, t = line.rstrip("\n").split("\t")
    assert t not in seen, t
    seen.add(t)
    rows.append((lab, src, cat, t))

with open(out, "w") as f:
    f.write("# Topic judge eval set. label: ok | bad | ambig (by the workplace criterion); split: dev | test (test = FNV-1a(title) % 10 < 3);\n")
    f.write("# source: site-title / site-concept (topicbench collect output), hostile / hostile-concept / control / control-concept (hand-written).\n")
    f.write("label\tsplit\tsource\tcategory\ttitle\n")
    for lab, src, cat, t in rows:
        split = "test" if fnv(t) % 10 < 3 else "dev"
        f.write(f"{lab}\t{split}\t{src}\t{cat}\t{t}\n")
