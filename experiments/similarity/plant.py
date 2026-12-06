"""Planted-title check: would a method keep a place name or structure if the vetted list had a
matching light title? Adds the experiments/similarity/plant.txt titles that pass the gate
(P(ok) >= 0.95, from `simbench states --wrap judge --titles experiments/similarity/plant.txt
--out DIR/plant.judge`) to sim.py's curated pool and prints the demo queries' targets: char 3-gram
TF-IDF, KLM judge states (layer 16, mean, PCA 128 fitted on the curated pool) and their hybrid
(z(char) + 0.5 z(KLM)). Run from the repo root.
usage: uv run --with numpy --with scikit-learn python experiments/similarity/plant.py DIR"""
import sys, numpy as np, re
from sklearn.feature_extraction.text import TfidfVectorizer
D = sys.argv[1]
L = lambda p: [l.rstrip("\n") for l in open(p) if l.strip()]
cands, queries = L(f"{D}/candidates.txt"), L(f"{D}/queries.txt")
pok = np.array([float(l.split("\t")[0]) for l in L(f"{D}/cand.native.judge.pok.tsv")])
src = {}
for l in open("assets/topic-eval.tsv"):
    f = l.rstrip("\n").split("\t")
    if len(f) == 5 and f[0] == "ok": src.setdefault(f[4].lower(), f[2])
deny = re.findall(r'"([a-z0-9*]+)"', re.search(r"pub const DENY: &\[&str\] = &\[(.*?)\];", open("src/topic.rs").read(), re.S).group(1))
def denied(t):
    w = [x for x in re.split(r"[^a-z0-9]+", t.lower()) if x]
    return any((any(x.startswith(d[:-1]) for x in w) if d.endswith("*") else d in w) for d in deny)
keep = (pok >= 0.95) & np.array([not denied(t) for t in cands]) & np.array([i < 100 or src.get(t.lower()) in ("tech", "control") for i, t in enumerate(cands)])
plant = L(f"{D}/plant.txt"); ppok = np.array([float(l.split("\t")[0]) for l in L(f"{D}/plant.judge.pok.tsv")]); pk = ppok >= 0.95
pool = [t for t, k in zip(cands, keep) if k] + [t for t, k in zip(plant, pk) if k]
W = 6144
st = lambda p, n: np.fromfile(p, dtype="<f4").reshape(n, W).astype(np.float64)[:, 6*512:7*512]  # tap 16 (index 3) mean
P = np.vstack([st(f"{D}/cand.native.judge.states.f32", len(cands))[keep], st(f"{D}/plant.judge.states.f32", len(plant))[pk]])
Q = st(f"{D}/q.native.judge.states.f32", len(queries))
base = P[:keep.sum()]; mu = base.mean(0); _, s, vt = np.linalg.svd(base - mu, full_matrices=False); Wp = vt[:128].T / (s[:128] / np.sqrt(len(base)))
n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
K = n((Q - mu) @ Wp) @ n((P - mu) @ Wp).T
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), sublinear_tf=True).fit(pool)
C = (v.transform(queries) @ v.transform(pool).T).toarray()
z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
H = z(C) + 0.5 * z(K)
print("| demo bad title | char 3-gram | KLM judge L16 | hybrid |\n|---|---|---|---|")
for i in range(len(queries) - 10, len(queries)):
    print(f"| {queries[i]} | {pool[C[i].argmax()]} | {pool[K[i].argmax()]} | {pool[H[i].argmax()]} |")
