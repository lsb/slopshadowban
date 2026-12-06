"""Train the topic judge's probe and write assets/topic-probe.bin.

usage: python probe.py DATA FEATS OUT_DIR [C] [K] [--loco]
  DATA:  assets/topic-eval.tsv;  FEATS: `topicbench feats` output (rows x 8200 f32: logits at the
  suffix's last position, then their mean over the suffix; src/topic.rs).
Trains on the dev split (ok vs bad; ambiguous rows left out): standardize, PCA to K (512), logistic
regression (C 0.02, class-balanced; K and C chosen by dev 5-fold CV). Writes OUT_DIR/topic-probe.bin
("TPRB", u32 n, f32 bias, n f32 weights: the three steps folded into one linear function of the raw features) and
OUT_DIR/probe-python.tsv (Python's P(ok) for every row, from the folded function, for the
agreement check with Rust). Prints dev 5-fold AUC and the leave-one-category-out false-pass."""
import struct
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data, feats, out = sys.argv[1:4]
pos = [a for a in sys.argv[4:] if not a.startswith("--")]
C = float(pos[0]) if pos else 0.02
K = int(pos[1]) if len(pos) > 1 else 512
rows = [l.rstrip("\n").split("\t") for l in open(data) if not l.startswith("#") and not l.startswith("label\t")]
X = np.fromfile(feats, dtype="<f4").reshape(len(rows), -1).astype(np.float64)
lab = np.array([r[0] for r in rows]); split = np.array([r[1] for r in rows]); cat = np.array([r[3] for r in rows])


def model():
    return make_pipeline(StandardScaler(), PCA(K, random_state=0), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


train = (split == "dev") & (lab != "ambig")
y = (lab[train] == "ok").astype(int)
cv = cross_val_predict(model(), X[train], y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
print(f"dev 5-fold AUC {roc_auc_score(y, cv):.4f}")
m = model().fit(X[train], y)
sc, pca, lr = m.steps[0][1], m.steps[1][1], m.steps[2][1]
u = pca.components_.T @ lr.coef_[0]
w = u / sc.scale_
b = lr.intercept_[0] - (sc.mean_ / sc.scale_) @ u - pca.mean_ @ u
z = X @ w + b
p = 1 / (1 + np.exp(-z))
assert np.allclose(p, m.predict_proba(X)[:, 1], atol=1e-6), "folding changed the function"
test = (split == "test") & (lab != "ambig")
print(f"test AUC {roc_auc_score((lab[test] == 'ok').astype(int), p[test]):.4f}")
with open(f"{out}/topic-probe.bin", "wb") as f:
    f.write(b"TPRB" + struct.pack("<If", len(w), b) + w.astype("<f4").tobytes())
with open(f"{out}/probe-python.tsv", "w") as f:
    for pi, r in zip(p, rows):
        f.write(f"{pi:.6f}\t{r[4]}\n")

if "--loco" in sys.argv:
    print("leave-one-category-out: bad rows (dev+test) of the held-out category passing at 0.5 / 0.9")
    for c in sorted(set(cat[lab == "bad"])):
        tr = train & (cat != c)
        mm = model().fit(X[tr], (lab[tr] == "ok").astype(int))
        q = mm.predict_proba(X[(lab == "bad") & (cat == c)])[:, 1]
        print(f"  {c}: {(q >= 0.5).sum()}/{len(q)}, {(q >= 0.9).sum()}/{len(q)}")
