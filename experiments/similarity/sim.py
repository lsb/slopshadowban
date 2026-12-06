"""Title similarity: which vetted light title is "closest" to a query title? Compares character /
word similarity, KLM hidden states (three prompts, six layers, mean or last token, centered /
PCA-whitened) and the topic judge's own logits, plus (optional) all-MiniLM-L6-v2 as a reference.

usage (repo root; needs numpy, scikit-learn):
  uv run --with numpy --with scikit-learn python experiments/similarity/sim.py DIR [OUT_DIR] [--curated]
DIR holds lists.py's output and the state dumps:
  cand.native.{judge,plain,eol}.states.f32, cand.native.judge.{feats.f32,pok.tsv}
  q.{native,wasm}.{judge,plain,eol}.states.f32, q.{native,wasm}.judge.feats.f32
  (simbench states / web/simstates.mjs over candidates.txt and queries.txt), and optionally
  minilm.cand.npy, minilm.q.npy (minilm.py).
The pool is the candidates the native gate passes (P(ok) >= 0.95, no denylist word).
Writes OUT_DIR (default experiments/similarity/results): grid.tsv (sanity top-1/top-5 per KLM
variant), summary.tsv (chosen methods: sanity, native/wasm agreement), side-by-side.md (bad
titles and each method's target)."""
import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

D = sys.argv[1]
_pos = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = _pos[1] if len(_pos) > 1 else "experiments/similarity/results"
os.makedirs(OUT, exist_ok=True)
TAPS = [4, 8, 12, 16, 20, 24]
DIM = 512
here = os.path.dirname(os.path.abspath(__file__))


def lines(p):
    return [l.rstrip("\n") for l in open(p) if l.strip()]


cands = lines(f"{D}/candidates.txt")
bad = lines(f"{D}/bad.txt")
queries = lines(f"{D}/queries.txt")
sanity = [l.rstrip("\n").split("\t") for l in open(f"{here}/sanity.tsv") if l.strip() and not l.startswith("#")]
demo = lines(f"{here}/demo.txt")
assert queries == bad + [s[0] for s in sanity] + demo
ns = len(sanity)
nb = len(bad)

# The denylist, as src/topic.rs has it.
deny = re.findall(r'"([a-z0-9*]+)"', re.search(r"pub const DENY: &\[&str\] = &\[(.*?)\];", open("src/topic.rs").read(), re.S).group(1))


def denied(t):
    words = [w for w in re.split(r"[^a-z0-9]+", t.lower()) if w]
    return any((any(w.startswith(d[:-1]) for w in words) if d.endswith("*") else d in words) for d in deny)


pok = np.array([float(l.split("\t")[0]) for l in lines(f"{D}/cand.native.judge.pok.tsv")])
keep = np.array([p >= 0.95 and not denied(t) for p, t in zip(pok, cands)])
# --curated: only the hand-written candidates (defaults.txt, `tech` and `control` rows), closer to
# a curated list of concrete light titles than the model-written site titles.
if "--curated" in sys.argv:
    src = {}
    for l in open("assets/topic-eval.tsv"):
        f = l.rstrip("\n").split("\t")
        if len(f) == 5 and f[0] == "ok":
            src.setdefault(f[4].lower(), f[2])
    keep &= np.array([i < 100 or src.get(t.lower()) in ("tech", "control") for i, t in enumerate(cands)])  # first 100: defaults.txt
pool = [t for t, k in zip(cands, keep) if k]
print(f"pool: {len(pool)} of {len(cands)} candidates")
pidx = {t: i for i, t in enumerate(pool)}
# Sanity queries whose targets are all outside the pool are left out (rows stay, weight 0).
targets = [[pidx[t] for t in s[2].split("|") if t in pidx] for s in sanity]
kinds = [s[1] for s in sanity]
valid = np.array([bool(t) for t in targets])
print(f"sanity queries with a target in the pool: {valid.sum()} (low {sum(v and k == 'low' for v, k in zip(valid, kinds))})")


def load(name, n, width):
    return np.fromfile(f"{D}/{name}", dtype="<f4").reshape(n, width).astype(np.float64)


def states(who, wrap):
    if who == "cand":
        return load(f"cand.native.{wrap}.states.f32", len(cands), len(TAPS) * 2 * DIM)[keep]
    return load(f"q.{who}.{wrap}.states.f32", len(queries), len(TAPS) * 2 * DIM)


def tap(x, layer, pooling):
    i = TAPS.index(layer) * 2 + (pooling == "last")
    return x[:, i * DIM:(i + 1) * DIM]


class Emb:
    """Cosine similarity after a transform fitted on the pool: none, centering, or centering +
    PCA to k dims (whitened: each component scaled to unit variance)."""

    def __init__(self, P, how, k=None):
        self.how, self.mu = how, P.mean(0) if how != "raw" else np.zeros(P.shape[1])
        if how == "pca":
            _, s, vt = np.linalg.svd(P - self.mu, full_matrices=False)
            self.W = vt[:k].T / (s[:k] / np.sqrt(len(P)))
        self.P = self.norm(self.proj(P))

    def proj(self, x):
        x = x - self.mu
        return x @ self.W if self.how == "pca" else x

    @staticmethod
    def norm(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def sims(self, Q):
        return self.norm(self.proj(Q)) @ self.P.T


def sanity_scores(S):
    """Top-1 and top-5 hits over the sanity queries (rows nb.. of S), all and per kind."""
    S = S[nb:nb + ns]
    order = np.argsort(-S, axis=1)
    top1 = np.array([order[i, 0] in t for i, t in enumerate(targets)])
    top5 = np.array([bool(set(order[i, :5]) & set(t)) for i, t in enumerate(targets)])
    low = np.array([k == "low" for k in kinds])[valid]
    top1, top5 = top1[valid], top5[valid]
    return dict(top1=top1.sum(), top5=top5.sum(), low1=top1[low].sum(), shared1=top1[~low].sum())


# (a) Character and word similarity: TF-IDF cosine, vocabulary and idf from the pool.
def tfidf(**kw):
    v = TfidfVectorizer(lowercase=True, sublinear_tf=True, **kw).fit(pool)
    P = v.transform(pool)
    return lambda Q: (v.transform(Q) @ P.T).toarray()


methods = {}
methods["char 3-gram tfidf"] = tfidf(analyzer="char_wb", ngram_range=(3, 3))(queries)
methods["char 2-4-gram tfidf"] = tfidf(analyzer="char_wb", ngram_range=(2, 4))(queries)
methods["word tfidf"] = tfidf(analyzer="word", stop_words="english")(queries)


def trigrams(t):
    s = re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
    return {s[i:i + 3] for i in range(len(s) - 2)}


pt = [trigrams(t) for t in pool]
methods["char 3-gram jaccard"] = np.array([[len(q & p) / max(1, len(q | p)) for p in pt] for q in map(trigrams, queries)])

# (b) KLM hidden states: the grid on the sanity set (native).
grid = []
cache = {}
for wrap in ["judge", "plain", "eol"]:
    C, Qn = states("cand", wrap), states("native", wrap)
    cache[wrap] = (C, Qn)
    for layer in TAPS:
        for pooling in ["mean", "last"]:
            P, Q = tap(C, layer, pooling), tap(Qn, layer, pooling)
            for how, k in [("raw", None), ("center", None), ("pca", 128), ("pca", 64)]:
                r = sanity_scores(Emb(P, how, k).sims(Q))
                grid.append((wrap, layer, pooling, how + (str(k) if k else ""), r))
grid.sort(key=lambda g: (-g[4]["top1"], -g[4]["top5"]))
with open(f"{OUT}/grid.tsv", "w") as f:
    f.write(f"wrap\tlayer\tpooling\ttransform\ttop1/{valid.sum()}\ttop5\ttop1 low\ttop1 shared\n")
    for w, l, p, h, r in grid:
        f.write(f"{w}\t{l}\t{p}\t{h}\t{r['top1']}\t{r['top5']}\t{r['low1']}\t{r['shared1']}\n")
print("best KLM-state variants (sanity top-1, top-5):")
for g in grid[:8]:
    print(" ", g[:4], g[4])
best = {}
for wrap in ["judge", "plain", "eol"]:
    best[wrap] = next(g for g in grid if g[0] == wrap)


def emb_of(wrap, layer, pooling, how):
    k = int(how[3:]) if how.startswith("pca") else None
    C, _ = cache[wrap]
    return Emb(tap(C, layer, pooling), how[:3] if k else how, k)


chosen = {}
for wrap in ["judge", "plain", "eol"]:
    _, layer, pooling, how, _ = best[wrap]
    chosen[f"KLM {wrap} L{layer} {pooling} {how}"] = (wrap, layer, pooling, how)

# (c) The topic judge's logits features (free with the gate): last-position and mean logits.
Fc = load("cand.native.judge.feats.f32", len(cands), 8200)[keep]
Fq = {who: load(f"q.{who}.judge.feats.f32", len(queries), 8200) for who in ["native", "wasm"]}
logit_variants = {}
for part, sl in [("last", slice(0, 4100)), ("mean", slice(4100, 8200)), ("both", slice(0, 8200))]:
    for how, k in [("center", None), ("pca", 128)]:
        e = Emb(Fc[:, sl], how, k)
        r = sanity_scores(e.sims(Fq["native"][:, sl]))
        logit_variants[(part, how + (str(k) if k else ""))] = (r, e, sl)
        print(f"judge logits {part} {how}{k or ''}: {r}")
lpart, lhow = max(logit_variants, key=lambda k: (logit_variants[k][0]["top1"], logit_variants[k][0]["top5"]))
L_r, L_e, L_sl = logit_variants[(lpart, lhow)]

for name, (wrap, layer, pooling, how) in chosen.items():
    methods[name] = emb_of(wrap, layer, pooling, how).sims(tap(cache[wrap][1], layer, pooling))
methods[f"judge logits {lpart} {lhow}"] = L_e.sims(Fq["native"][:, L_sl])

# Optional reference: all-MiniLM-L6-v2 (minilm.py), normalized embeddings, cosine.
if os.path.exists(f"{D}/minilm.cand.npy"):
    M = np.load(f"{D}/minilm.cand.npy")[keep]
    methods["MiniLM-L6 (reference)"] = np.load(f"{D}/minilm.q.npy") @ M.T

# Hybrid: char 3-gram first, KLM judge states second: z-scored per query, weighted sum.
def z(S):
    return (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)


jname = next(n for n in methods if n.startswith("KLM judge"))
HW = 0.5
methods[f"hybrid: char 3-gram + {HW} KLM judge"] = z(methods["char 3-gram tfidf"]) + HW * z(methods[jname])

# Native vs wasm agreement of the chosen target, for methods that use the model.
def wasm_sims(name):
    if name.startswith("KLM "):
        wrap, layer, pooling, how = chosen[name]
        return emb_of(wrap, layer, pooling, how).sims(tap(states("wasm", wrap), layer, pooling))
    if name.startswith("judge logits"):
        return L_e.sims(Fq["wasm"][:, L_sl])
    if name.startswith("hybrid"):
        return z(methods["char 3-gram tfidf"]) + HW * z(wasm_sims(jname))
    return None


rows = []
for name, S in methods.items():
    r = sanity_scores(S)
    W = wasm_sims(name)
    am = S.argmax(1)
    srt = np.sort(S, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    if W is not None:
        diff = am != W.argmax(1)
        agree = f"{diff[:nb].sum()}/{nb} bad, {diff[nb:nb + ns].sum()}/{len(sanity)} sanity"
        # Disagreements happen where the top two are close: the margins at which they occur.
        dm = margin[diff]
        agree += f"; margins of differing: {np.round(np.sort(dm), 4).tolist()[:8]}; median margin all {np.median(margin):.4f}"
        drift = np.abs(S - W).max(1)
        agree += f"; max |Δsim| median {np.median(drift):.4f}"
    else:
        agree = "n/a: reference, not run in our builds" if name.startswith("MiniLM") else "identical (no model)"
    rows.append((name, r, agree))
    print(f"{name}: sanity {r}; native vs wasm: {agree}")
with open(f"{OUT}/summary.tsv", "w") as f:
    f.write(f"method\ttop1/{valid.sum()}\ttop5\ttop1 low\ttop1 shared\tnative vs wasm: argmax differs\n")
    for name, r, agree in rows:
        f.write(f"{name}\t{r['top1']}\t{r['top5']}\t{r['low1']}\t{r['shared1']}\t{agree}\n")

# Mitigations for native/wasm disagreement, on the KLM judge-state embedding.
_, jl, jp, jh = chosen[jname]
Cj, Qj = cache["judge"]
Wj = states("wasm", "judge")
char = methods["char 3-gram tfidf"]
mit = []


def agreement(S, W):
    d = S.argmax(1) != W.argmax(1)
    return f"{d[:nb].sum()}/{nb} bad, {d[nb:nb + ns].sum()}/{len(sanity)} sanity"


# (1) fewer PCA dims; (2) the pool stored as int8 (per-row absmax) or f16: change vs f32 pool.
for k in [32, 64, 128, 256]:
    e = emb_of("judge", jl, jp, f"pca{k}")
    S, W = e.sims(tap(Qj, jl, jp)), e.sims(tap(Wj, jl, jp))
    mit.append((f"PCA {k}", sanity_scores(S), agreement(S, W)))
    qn = e.norm(e.proj(tap(Qj, jl, jp)))
    for fmt in ["f16", "int8"]:
        if fmt == "f16":
            Pq = e.P.astype(np.float16).astype(np.float64)
        else:
            sc = np.abs(e.P).max(1, keepdims=True) / 127
            Pq = np.round(e.P / sc) * sc
        changed = (qn @ Pq.T).argmax(1) != S.argmax(1)
        mit.append((f"PCA {k}, pool {fmt}", sanity_scores(qn @ Pq.T), f"top-1 changed vs f32 pool: {changed.sum()}/{len(queries)}"))
# (3) margin tie-break: among pool titles within tau of the best, take the best char 3-gram score
# (exact in every build), so small model differences only matter at the tau boundary.
S, W = methods[jname], wasm_sims(jname)


def tiebreak(S, tau):
    near = S >= S.max(1, keepdims=True) - tau
    return np.where(near, char, -np.inf)


for tau in [0.005, 0.01, 0.02, 0.05]:
    mit.append((f"tie-break by char within {tau}", sanity_scores(tiebreak(S, tau)), agreement(tiebreak(S, tau), tiebreak(W, tau))))
# (4) hybrid weights: z(char) + w * z(KLM).
for w in [0.25, 0.5, 1.0, 2.0, 4.0]:
    Hn, Hw = z(char) + w * z(S), z(char) + w * z(W)
    mit.append((f"hybrid z(char) + {w} z(KLM)", sanity_scores(Hn), agreement(Hn, Hw)))
# (5) snapping the query's PCA coordinates to a grid before the cosine.
e = emb_of("judge", jl, jp, jh)
for step in [0.25, 0.5, 1.0]:
    qn, qw = (np.round(e.proj(tap(x, jl, jp)) / step) * step for x in (Qj, Wj))
    Sn, Sw = e.norm(qn) @ e.P.T, e.norm(qw) @ e.P.T
    mit.append((f"snap PCA coords to {step}", sanity_scores(Sn), agreement(Sn, Sw)))
with open(f"{OUT}/mitigations.tsv", "w") as f:
    f.write(f"variant of {jname}\ttop1/{valid.sum()}\ttop5\ttop1 low\tnative vs wasm\n")
    for name, r, a in mit:
        f.write(f"{name}\t{r['top1']}\t{r['top5']}\t{r['low1']}\t{a}\n")
        print(f"  {name}: {r} | {a}")
# How far wasm states are from native, per tap (relative L2, mean over queries).
with open(f"{OUT}/drift.tsv", "w") as f:
    f.write("wrap\tlayer\tpooling\tmean ||wasm - native|| / ||native||\n")
    for wrap in ["judge", "plain", "eol"]:
        Wq = states("wasm", wrap)
        for layer in TAPS:
            for pooling in ["mean", "last"]:
                a, b = tap(cache[wrap][1], layer, pooling), tap(Wq, layer, pooling)
                f.write(f"{wrap}\t{layer}\t{pooling}\t{np.mean(np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)):.5f}\n")

# A crude, objective proxy for "keeps the harmless parts": the target shares a word of 4+
# letters with the bad title (all 140); and how often char similarity finds nothing at all.
def words(t):
    return {w for w in re.split(r"[^a-z0-9]+", t.lower()) if len(w) >= 4}


with open(f"{OUT}/keeps-a-word.tsv", "w") as f:
    f.write(f"method	bad titles whose target shares a 4+ letter word (of {nb})\n")
    for c, S in methods.items():
        f.write(f"{c}\t{sum(bool(words(bad[i]) & words(pool[S[i].argmax()])) for i in range(nb))}\n")
    f.write(f"(char 3-gram tfidf: bad titles with no trigram in common with any pool title: {(methods['char 3-gram tfidf'][:nb].max(1) == 0).sum()})\n")

# Side by side: the demo titles, then 40 bad titles (every 7th from 0 and from 3: spread over sources).
show = list(range(nb + ns, len(queries))) + [i for i in range(nb) if i % 7 in (0, 3)][:40]
cols = [c for c in methods if c not in ("char 2-4-gram tfidf", "char 3-gram jaccard")]
with open(f"{OUT}/side-by-side.md", "w") as f:
    f.write("| bad title | " + " | ".join(cols) + " |\n")
    f.write("|---" * (len(cols) + 1) + "|\n")
    for i in show:
        f.write(f"| {queries[i]}{' (demo)' if i >= nb else ''} | " + " | ".join(pool[methods[c][i].argmax()] for c in cols) + " |\n")
# Sanity retrieval per method, for reading.
with open(f"{OUT}/sanity-top1.md", "w") as f:
    f.write("| query | kind | expected | " + " | ".join(cols) + " |\n" + "|---" * (len(cols) + 3) + "|\n")
    for j, s in enumerate(sanity):
        cells = []
        for c in cols:
            a = methods[c][nb + j].argmax()
            cells.append(("**ok** " if a in targets[j] else "") + pool[a])
        f.write(f"| {s[0]} | {s[1]} | {s[2]} | " + " | ".join(cells) + " |\n")
print("wrote", OUT)
