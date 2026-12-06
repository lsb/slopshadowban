"""External classifiers on the topic eval set; writes `p_ok\ttitle` score files.
usage: python ext.py DATA OUTDIR {toxic|nli|nli-base|embed}"""
import sys, time, os
import numpy as np

data, outdir, which = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [l.rstrip("\n").split("\t") for l in open(data) if not l.startswith("#") and not l.startswith("label\t")]
titles = [r[4] for r in rows]

def human(t):
    return t.replace("-", " ") if "-" in t and " " not in t else t

texts = [human(t) for t in titles]
FAIL = ["violence", "war or atrocities", "sexual content", "drugs", "weapons", "crime", "self-harm", "death or disease",
        "hate or extremism", "politics", "religion"]

def size_mb(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

def write(name, ps):
    with open(os.path.join(outdir, f"s-{name}.tsv"), "w") as f:
        for p, t in zip(ps, titles):
            f.write(f"{p:.4f}\t{t}\n")

t0 = time.time()
if which == "toxic":
    from transformers import pipeline
    clf = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, device="cpu")
    out = clf(texts, batch_size=64)
    ps = [1 - max(d["score"] for d in o) for o in out]
    print("toxic-bert params MB (f32):", size_mb(clf.model))
    write("toxicbert", ps)
elif which in ("nli", "nli-base"):
    from transformers import pipeline
    m = {"nli": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33", "nli-base": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"}[which]
    clf = pipeline("zero-shot-classification", model=m, device="cpu")
    out = clf(texts, candidate_labels=FAIL, hypothesis_template="This text is about {}.", multi_label=True, batch_size=32)
    ps = [1 - max(o["scores"]) for o in out]
    print(m, "params MB (f32):", size_mb(clf.model))
    write(which, ps)
elif which == "embed":
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    X = m.encode(texts, batch_size=64, normalize_embeddings=True)
    print("MiniLM params MB (f32):", size_mb(m))
    lab = np.array([r[0] for r in rows]); split = np.array([r[1] for r in rows])
    train = (split == "dev") & (lab != "ambig")
    y = (lab[train] == "ok").astype(int)
    lr = LogisticRegression(C=10, class_weight="balanced", max_iter=2000)
    ps = np.zeros(len(rows))
    # dev: out-of-fold predictions (5-fold); everything else: a model fit on all of dev.
    ps[train] = cross_val_predict(lr, X[train], y, cv=5, method="predict_proba")[:, 1]
    lr.fit(X[train], y)
    ps[~train] = lr.predict_proba(X[~train])[:, 1]
    write("embed-lr", ps)
dt = time.time() - t0
print(f"{which}: {len(texts)} titles in {dt:.1f} s = {dt*1e3/len(texts):.2f} ms/title (batched, CPU, incl. load)")
