"""Seed the snippet pool with paragraphs the model wrote in earlier experiments.

usage: python3 -I scripts/harvest_snippets.py OUT FILE...
Strips tags, keeps unique paragraphs of >= 200 characters, skips chat-ish openers/closers;
paragraphs are separated by blank lines.
"""
import re, sys
seen, out = set(), []
for f in sys.argv[2:]:
    t = re.sub(r"<[^>]*>", "\n", open(f, encoding="utf-8").read())
    for p in re.split(r"\n", t):
        p = " ".join(p.split())
        if len(p) >= 200 and not p.startswith(("Certainly", "These paragraphs", "Therefore, I would")) and p not in seen:
            seen.add(p)
            out.append(p)
open(sys.argv[1], "w").write("\n\n".join(out) + "\n")
print(len(out), "snippets")
