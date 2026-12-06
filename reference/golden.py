"""Produce golden outputs from the official PyTorch implementation for checking the Rust port.

Usage: uv run python golden.py ../models/KLM-1.6 ../golden
Writes golden/<name>.json with prompt ids, greedy continuation ids, and the last-position
logits of the prompt, plus golden/<name>.logits.npy with logits for every prompt position.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

with safe_open(model_dir / "model.safetensors", "pt") as f:
    for k in sorted(f.keys()):
        sl = f.get_slice(k)
        print(f"{k}\t{sl.get_dtype()}\t{sl.get_shape()}")

tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True).eval()
torch.set_num_threads(8)

PROMPTS = {
    "colors": "The three primary colors are",
    "http": "GET /wp-login.php HTTP/1.1\nHost: example.com\nUser-Agent: python-requests/2.31\n\nHTTP/1.1 200 OK\nContent-Type: text/html\n\n",
    "eos_reset": "Hello world.<eos>Water boils at",
    "chat": "<|im_start|>system\n/no_think<|im_end|>\n<|im_start|>user\nWrite a haiku about rain.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
}

for name, text in PROMPTS.items():
    ids = tok(text)["input_ids"]
    x = torch.tensor([ids])
    with torch.no_grad():
        logits = model(x).logits[0].float().numpy()
        t0 = time.time()
        out = model.generate(x, max_new_tokens=32, do_sample=False)
        dt = time.time() - t0
    new = out[0, len(ids):].tolist()
    np.save(out_dir / f"{name}.logits.npy", logits)
    logits.astype("<f4").tofile(out_dir / f"{name}.logits.bin")
    json.dump({"text": text, "ids": ids, "greedy": new, "greedy_text": tok.decode(new),
               "tokens": tok.convert_ids_to_tokens(ids)},
              open(out_dir / f"{name}.json", "w"), indent=1)
    print(f"\n== {name}: {len(ids)} prompt tokens, 32 greedy tokens in {dt:.2f}s")
    print(repr(tok.decode(new)))
