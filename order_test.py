"""Word-order test: pairs of sentences with the same words in a different order. Run with MT_OUT / MT_ABL set."""
import json, os
from mt import load, translate, OUT
S = ["The dog bit the man.", "The man bit the dog.",
     "Tom loves Mary.", "Mary loves Tom.",
     "Tom is taller than Mary.", "Mary is taller than Tom.",
     "I gave her a book.", "She gave me a book.",
     "The cat is on the table.", "The table is on the cat.",
     "Is he a teacher?", "He is a teacher."]
m, ten, tzh = load()
beam = translate(m, ten, tzh, S, "beam")
for i in range(0, len(S), 2):
    print(f"  {S[i]:28s} {beam[i]:16s} | {S[i+1]:28s} {beam[i+1]}")
(OUT / "order_test.json").write_text(json.dumps(dict(zip(S, beam)), ensure_ascii=False, indent=1), encoding="utf-8")
