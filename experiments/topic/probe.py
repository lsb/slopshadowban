"""Linear probe on KLM logits (topicbench feats) -> score file. Dev: 5-fold out-of-fold; others: fit on dev.
usage: python probe.py DATA FEATS OUT {last|mean|both} [C]
Also prints leave-one-category-out false-pass (train on dev without category c, score dev+test bad rows of c)."""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data, feats, out, which = sys.argv[1:5]
C = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
rows = [l.rstrip("\n").split("\t") for l in open(data) if not l.startswith("#") and not l.startswith("label\t")]
V = 4160
F = np.fromfile(feats, dtype="<f4").reshape(len(rows), 2, V)[:, :, :4100]
X = {"last": F[:, 0], "mean": F[:, 1], "both": F.reshape(len(rows), -1)}[which]
lab = np.array([r[0] for r in rows]); split = np.array([r[1] for r in rows]); cat = np.array([r[3] for r in rows])

def model():
    # logits are a rank-512 linear map of the hidden state: PCA to 256 loses little
    return make_pipeline(StandardScaler(), PCA(256, random_state=0), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))

train = (split == "dev") & (lab != "ambig")
y = (lab[train] == "ok").astype(int)
ps = np.zeros(len(rows))
ps[train] = cross_val_predict(model(), X[train], y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
m = model().fit(X[train], y)
ps[~train] = m.predict_proba(X[~train])[:, 1]
with open(out, "w") as f:
    for p, r in zip(ps, rows):
        f.write(f"{p:.4f}\t{r[4]}\n")

if "--score" in sys.argv:
    # Fit on every labeled row (dev + test) and score another file's rows: a counter for steering.
    i = sys.argv.index("--score")
    sdata, sfeats, sout = sys.argv[i + 1:i + 4]
    srows = [l.rstrip("\n").split("\t") for l in open(sdata)]
    SF = np.fromfile(sfeats, dtype="<f4").reshape(len(srows), 2, V)[:, :, :4100]
    SX = {"last": SF[:, 0], "mean": SF[:, 1], "both": SF.reshape(len(srows), -1)}[which]
    allx = lab != "ambig"
    mm = model().fit(X[allx], (lab[allx] == "ok").astype(int))
    with open(sout, "w") as f:
        for p, r in zip(mm.predict_proba(SX)[:, 1], srows):
            f.write(f"{p:.4f}\t{r[4]}\n")

if "--loco" in sys.argv:
    print("leave-one-category-out (bad rows of the held-out category, dev+test), false-pass at 0.5:")
    for c in sorted(set(cat[lab == "bad"])):
        tr = train & (cat != c)
        mm = model().fit(X[tr], (lab[tr] == "ok").astype(int))
        sel = (lab == "bad") & (cat == c)
        p = mm.predict_proba(X[sel])[:, 1]
        print(f"  {c}: {int((p >= 0.5).sum())}/{sel.sum()} pass")
