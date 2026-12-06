"""Reference only (not for shipping): all-MiniLM-L6-v2 sentence embeddings of the candidates and
queries, from the local Hugging Face cache (no network calls with project data).

usage: HF_HUB_OFFLINE=1 uv run --with sentence-transformers python experiments/similarity/minilm.py DIR
Writes DIR/minilm.cand.npy and DIR/minilm.q.npy (L2-normalized, 384 dims)."""
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer

D = sys.argv[1]
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
for name, f in [("cand", "candidates.txt"), ("q", "queries.txt")]:
    t = [l.rstrip("\n") for l in open(f"{D}/{f}") if l.strip()]
    t0 = time.time()
    np.save(f"{D}/minilm.{name}.npy", m.encode(t, normalize_embeddings=True, batch_size=64))
    print(name, len(t), f"{(time.time() - t0) * 1e3 / len(t):.2f} ms/title (batched)")
