"""Does the probe give the same decisions in every build? Builds round int8 activations
differently (native sdot, native without sdot, wasm: logits differ by up to ~1, step 14), so the
same title gets slightly different features. For probe settings, trains on dev and prints, per
build, test AUC and test false-pass/false-block at THR, and how many decisions (all rows) differ
between builds.
usage: python xbuild.py DATA THR NAME=FEATS... """
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data, thr = sys.argv[1], float(sys.argv[2])
rows = [l.rstrip("\n").split("\t") for l in open(data) if not l.startswith("#") and not l.startswith("label\t")]
F = {a.split("=")[0]: np.fromfile(a.split("=")[1], dtype="<f4").reshape(len(rows), -1).astype(np.float64) for a in sys.argv[3:]}
lab = np.array([r[0] for r in rows]); split = np.array([r[1] for r in rows]); src = np.array([r[2] for r in rows])
train = (split == "dev") & (lab != "ambig")
test = split == "test"
y = (lab[train] == "ok").astype(int)


def center(X):
    # Logits are shift-invariant: subtract each block's mean over the vocabulary.
    h = X.shape[1] // 2
    return np.hstack([X[:, :h] - X[:, :h].mean(1, keepdims=True), X[:, h:] - X[:, h:].mean(1, keepdims=True)])


for name, k, C, cen, stack in [
    ("base", 256, 0.05, False, False),
    ("center", 256, 0.05, True, False),
    ("pca64", 64, 0.05, False, False),
    ("C0.005", 256, 0.005, False, False),
    ("stack", 256, 0.05, False, True),
    ("stack+center", 256, 0.05, True, True),
    ("stack+pca64", 64, 0.05, False, True),
]:
    fx = (lambda X: center(X)) if cen else (lambda X: X)
    m = make_pipeline(StandardScaler(), PCA(k, random_state=0), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    if stack:
        m.fit(np.vstack([fx(F[b][train]) for b in F]), np.concatenate([y] * len(F)))
    else:
        m.fit(fx(F["native"][train]), y)
    P = {b: m.predict_proba(fx(F[b]))[:, 1] for b in F}
    out = []
    for b, p in P.items():
        bad = test & (lab == "bad"); okh = test & (lab == "ok") & np.char.startswith(src, "site")
        auc = roc_auc_score((lab[test & (lab != "ambig")] == "ok").astype(int), p[test & (lab != "ambig")])
        out.append(f"{b}: AUC {auc:.3f} fp {(p[bad] >= thr).sum()}/{bad.sum()} fb-site {(p[okh] < thr).mean()*100:.1f}%")
    names = list(P)
    diffs = [f"{a}/{b} {((P[a] >= thr) != (P[b] >= thr)).sum()} (max|d| {np.abs(P[a]-P[b]).max():.3f})" for i, a in enumerate(names) for b in names[i + 1:]]
    print(f"{name:13} " + "; ".join(out) + " | differ: " + ", ".join(diffs))
