"""Fluency statistics for the 12 demo prompts, which are not in the TinyStories paper (report Sec. 4.3).
Reads results/demo_cache.json only.

python -m eval.new_prompts
"""
import json, re

from eval.models import TS, OURS

if __name__ == "__main__":
    cache = json.load(open("results/demo_cache.json", encoding="utf-8"))
    print(f"{len(cache)} prompts\nmodel           words/story  repeated adjacent words per 100  ends with a full sentence")
    for m in TS + OURS:
        words = [re.findall(r"[A-Za-z']+", s[m].lower()) for s in cache.values()]
        rep = sum(a == b for w in words for a, b in zip(w, w[1:]))
        ends = sum(s[m].rstrip()[-1:] in '.!?"' for s in cache.values())
        n = sum(map(len, words))
        print(f"{m:14s}  {n / len(cache):11.0f}  {100 * rep / n:31.2f}  {ends:6d}/{len(cache)}")
