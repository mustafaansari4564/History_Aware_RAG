"""Draft multi-turn evaluation dialogues from YOUR library database with an LLM (OpenRouter etc.).

  python make_dialogues.py library.db --n 80            # ~80 LLM calls, resumable
Output: data/dialogues_draft.json (+ data/dialogues_review.csv).  YOU MUST REVIEW THEM, then save as data/dialogues.json.

How a dialogue is made
  1. sample threads (thread_name) that have enough text; one LLM call per thread returns a self-contained question,
     a short answer, a follow-up that refers back WITHOUT naming the topic, its answer, and gold keywords that must appear in the text;
  2. history = target turn + 1-3 distractor turns from OTHER threads (random positions, some by another user);
  3. final query = the follow-up; needed = position of the target turn; 10% are control dialogues (needed = []).
  dev/test are split by thread, so no thread appears in both splits.
State in the paper: questions/answers were LLM-drafted from the knowledge base and then human-checked."""
import argparse, collections, csv, json, os, random, re, sqlite3, sys
try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass

def clean(v):
    v = re.sub(r"<@[!&]?\d+>|<#\d+>|<a?:\w+:\d+>", " ", v or ""); v = re.sub(r"https?://\S+", " ", v)
    return re.sub(r"\s+", " ", v).strip()

PROMPT = """You are building a test set for a chatbot. Use ONLY the TEXT below.
Return ONLY a JSON object with these keys:
"question": a natural, self-contained user question that the TEXT answers (name the topic explicitly)
"answer": a 1-2 sentence answer using only the TEXT
"followup": a short NEXT question from the same user that depends on the previous one and refers to its topic with a pronoun or ellipsis (it / that / this / its / what about ...) and must NOT name the topic; it must be answerable from the TEXT
"followup_answer": 1-2 sentence answer to the follow-up, using only the TEXT
"question_keywords": 1-3 exact words/phrases copied from the TEXT that a correct answer to "question" must contain
"gold_keywords": 1-3 exact words/phrases copied from the TEXT that a correct answer to "followup" must contain

TOPIC: {name}
TEXT: {text}"""

def get_items(db, a, llm, cache_path):
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            r = json.loads(l); cache[r["thread"]] = r
    con = sqlite3.connect(f"file:{os.path.abspath(a.db)}?mode=ro", uri=True)
    by = collections.defaultdict(list)
    for name, text in con.execute("SELECT thread_name, text FROM chunks ORDER BY id"):
        t = clean(text)
        if t: by[name].append(t)
    pool = [n for n, ts in by.items() if len(ts) >= 2 and sum(len(t.split()) for t in ts) >= a.min_words]
    random.Random(a.seed).shuffle(pool)
    print(f"{len(pool)} usable threads; drafting up to {a.n} items ({len(cache)} cached)")
    items, tried = [], 0
    for name in pool:
        if len(items) >= a.n: break
        if name in cache: r = cache[name]
        else:
            tried += 1
            text = " ".join(by[name])[: a.max_chars]
            try:
                raw = llm.generate(PROMPT.format(name=name, text=text))
                m = re.search(r"\{.*\}", raw, re.S); j = json.loads(m.group(0))
            except Exception as e:
                print("  skip (LLM/JSON error):", name[:50], str(e)[:60]); continue
            r = dict(thread=name, text=text, **{k: j.get(k) for k in
                     ("question", "answer", "followup", "followup_answer", "question_keywords", "gold_keywords")})
            with open(cache_path, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if valid(r): items.append(r)
        else: print("  rejected:", name[:50])
    return items

def valid(r):
    try:
        low = r["text"].lower()
        kws = r["gold_keywords"]; qk = r["question_keywords"]
        if not (r["question"] and r["answer"] and r["followup"] and kws and qk): return False
        if not all(isinstance(k, str) and k.lower() in low for k in kws + qk): return False       # grounded in the text
        topic = {w for w in re.findall(r"[a-z]{6,}", r["thread"].lower())}
        if topic & set(re.findall(r"[a-z]{6,}", r["followup"].lower())): return False              # follow-up must not name the topic
        return len(r["followup"].split()) <= 14
    except Exception:
        return False

def build(items, a):
    rng = random.Random(a.seed)
    threads = sorted({r["thread"] for r in items}); rng.shuffle(threads)
    cut = len(threads) // 2
    split_of = {t: ("dev" if i < cut else "test") for i, t in enumerate(threads)}
    out = []
    for sp in ("dev", "test"):
        pool = [r for r in items if split_of[r["thread"]] == sp]
        for k, r in enumerate(pool):
            others = [o for o in pool if o is not r]
            if len(others) < 3: continue
            control = rng.random() < a.control
            nd = rng.choice([1, 2, 3]); dis = rng.sample(others, nd)
            turns = [(r, "target")] + [(o, "dis") for o in dis]
            if control: turns = [(o, "dis") for o in dis + [rng.choice([x for x in others if x not in dis] or others)]]
            rng.shuffle(turns)
            hist, needed = [], []
            for i, (o, kind) in enumerate(turns):
                hist.append(dict(user="u2" if (kind == "dis" and rng.random() < .3) else "u1",
                                 question=o["question"], answer=o["answer"], ts=60 * i))
                if kind == "target" and not control: needed.append(i)
            if control:
                q, gold = r["question"], r["question_keywords"]          # self-contained question, no history needed
            else:
                q, gold = r["followup"], r["gold_keywords"]
            out.append(dict(id=f"{sp[0]}{k+1}", split=sp, history=hist, query=q, query_user="u1",
                            query_ts=60 * len(hist) + 30, needed=needed, gold_keywords=gold,
                            _thread=r["thread"], _reviewed=False))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("db"); ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--control", type=float, default=0.1)
    ap.add_argument("--min-words", type=int, default=60); ap.add_argument("--max-chars", type=int, default=3500)
    ap.add_argument("--out", default="data/dialogues_draft.json")
    a = ap.parse_args()
    from har.llm import get_llm
    llm = get_llm(os.getenv("LLM_BACKEND", "openai"))
    items = get_items(a.db, a, llm, "data/dialogue_items_cache.jsonl")
    ds = build(items, a)
    json.dump(ds, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open("data/dialogues_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "split", "history (Q -> A)", "final query", "needed idx", "gold keywords", "thread", "OK? (y/n)"])
        for d in ds:
            w.writerow([d["id"], d["split"], " || ".join(f"[{i}] {t['question']} -> {t['answer']}" for i, t in enumerate(d["history"])),
                        d["query"], d["needed"], "; ".join(d["gold_keywords"]), d["_thread"], ""])
    print(f"wrote {len(ds)} dialogues ({sum(d['split']=='dev' for d in ds)} dev / {sum(d['split']=='test' for d in ds)} test) -> {a.out}")
    print("NEXT: open data/dialogues_review.csv, fix/delete bad rows in the JSON, then save as data/dialogues.json")
