"""Harvest a word list for procedural slop from text the model itself generated.

usage: python3 -I scripts/harvest_words.py OUT FILE...
Keeps lowercase ASCII words of 3-14 letters that appear as whole words in prose (HTML tags
stripped), minus a few function words; sorted, one per line.
"""
import re, sys
STOP = set("the and for are but not you all any can had her was one our out has his how its may new now old see two way who did get let put say she too use that with have this will your from they been more when were what which their there would about could other into than then them these some only also just like over such very most where while each well".split())
words = set()
for path in sys.argv[2:]:
    text = re.sub(r"<[^>]*>", " ", open(path, encoding="utf-8").read())
    for w in re.findall(r"(?<![A-Za-z'/.-])[a-z]{3,14}(?![A-Za-z'/.-])", text):
        if w not in STOP:
            words.add(w)
open(sys.argv[1], "w").write("\n".join(sorted(words)) + "\n")
print(len(words), "words")
