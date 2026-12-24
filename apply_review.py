"""Apply your review: keeps the dialogues you approved in data/dialogues_review.csv and writes data/dialogues.json.
In Excel, fill the last column "OK? (y/n)":  n / no / x = drop that dialogue;  anything else (blank, y) = keep.
Optional: edit the 'final query' or 'gold keywords' (separate several with ;) or 'needed idx' (e.g. [1] or [] ) cells and they are applied.
  python apply_review.py"""
import csv, json, sys, ast
draft = {d["id"]: d for d in json.load(open("data/dialogues_draft.json", encoding="utf-8"))}
keep, dropped, edited = [], 0, 0
for r in csv.DictReader(open("data/dialogues_review.csv", encoding="utf-8-sig")):
    d = draft.get(r["id"])
    if d is None: continue
    if r["OK? (y/n)"].strip().lower() in ("n", "no", "x", "drop"):
        dropped += 1; continue
    q = r["final query"].strip(); g = [k.strip() for k in r["gold keywords"].split(";") if k.strip()]
    try: nd = ast.literal_eval(r["needed idx"])
    except Exception: nd = d["needed"]
    if (q, g, nd) != (d["query"], d["gold_keywords"], d["needed"]): edited += 1
    d["query"], d["gold_keywords"], d["needed"] = q, g, list(nd)
    d["_reviewed"] = True; keep.append(d)
json.dump(keep, open("data/dialogues.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
dev = sum(d["split"] == "dev" for d in keep)
print(f"kept {len(keep)} ({dev} dev / {len(keep)-dev} test), dropped {dropped}, edited {edited} -> data/dialogues.json")
if min(dev, len(keep) - dev) < 20: print("WARNING: fewer than 20 dialogues in a split; results will be weak.")
