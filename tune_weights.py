"""Learn the history-scoring weights (w_sim, w_rec, w_fol, w_usr) and threshold theta on the DEV split.

  --method grid    : exhaustive search on the simplex (step 0.1) x theta grid
        objective  selection : J = mean F1(selected, needed) - lambda * mean(history_tokens / B_h)   (no LLM needed)
                   e2e       : J = mean answer accuracy of C5 - lambda * mean(history_tokens / B_h)  (uses the LLM)
  --method logreg  : logistic regression on turn-level labels (needed=1/other=0), weights clipped >=0 and normalised
Writes data/weights.json (used by eval.py and the bot).  Evaluate afterwards on the TEST split only.
"""
import argparse, itertools, json
import numpy as np
from har import Assistant, Weights
from har.embed import get_embedder
from har.llm import get_llm
from har.store import KnowledgeBase, HistoryStore
from har.selector import select_turns, features, est_tokens
from har import metrics

def prep(dialogues, emb):
    items = []
    for d in dialogues:
        s = HistoryStore(emb)
        for t in d["history"]: s.add("ch", t["user"], t["question"], t["answer"], ts=t["ts"])
        turns = s.turns("ch")
        items.append((d, s, turns, [t.id for t in turns], emb.embed(d["query"])))
    return items

def sel_objective(items, w, lam):
    f1s, toks = [], []
    for d, s, turns, ids, qv in items:
        keep, _ = select_turns(d["query"], qv, turns, d["query_user"], d["query_ts"], w)
        used = [ids.index(t.id) for t in keep]
        f1s.append(metrics.history_scores(used, d["needed"])[2])
        toks.append(sum(est_tokens(t.question) + est_tokens(t.answer) for t in keep) / w.budget)
    return float(np.mean(f1s) - lam * np.mean(toks))

def e2e_objective(items, w, lam, kb, emb, llm):
    acc, toks = [], []
    for d, s, turns, ids, qv in items:
        r = Assistant(kb, s, emb, llm, w).answer("C5", d["query"], d["query_user"], "ch", now=d["query_ts"], record=False)
        acc.append(metrics.accuracy(r.answer, d["gold_keywords"])); toks.append(r.history_tokens / w.budget)
    return float(np.mean(acc) - lam * np.mean(toks))

def simplex(step=0.1, dims=4):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=dims):
        if sum(c) == n: yield [x * step for x in c]

def grid(items, a, kb, emb, llm):
    res = []
    for ws in simplex(a.step):
        for th in a.thetas:
            w = Weights(sim=ws[0], rec=ws[1], fol=ws[2], usr=ws[3], theta=th)
            j = sel_objective(items, w, a.lam) if a.objective == "selection" else e2e_objective(items, w, a.lam, kb, emb, llm)
            res.append((j, w))
    res.sort(key=lambda r: -r[0])
    return res

def logreg(items, a):
    X, y = [], []
    for d, s, turns, ids, qv in items:
        for t, x in features(d["query"], qv, turns, d["query_user"], d["query_ts"], Weights()):
            X.append(x); y.append(1.0 if ids.index(t.id) in d["needed"] else 0.0)
    X, y = np.array(X), np.array(y)
    w, b = np.ones(4) * 0.25, 0.0
    for _ in range(4000):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = X.T @ (p - y) / len(y) + 1e-3 * w
        w = np.clip(w - 0.5 * g, 0, None); b -= 0.5 * float(np.mean(p - y))
    wn = w / w.sum() if w.sum() > 0 else np.ones(4) / 4
    scores = X @ wn
    best = max(((f1, th) for th in np.linspace(0.05, 0.6, 56) for f1 in
                [_f1(scores >= th, y)]), key=lambda r: r[0])
    return wn, float(best[1]), float(best[0])

def _f1(pred, y):
    tp = float(np.sum(pred & (y == 1))); fp = float(np.sum(pred & (y == 0))); fn = float(np.sum((~pred) & (y == 1)))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="data/kb.json"); ap.add_argument("--dialogues", default="data/dialogues.json")
    ap.add_argument("--method", default="grid", choices=["grid", "logreg"])
    ap.add_argument("--objective", default="selection", choices=["selection", "e2e"])
    ap.add_argument("--lam", type=float, default=0.1, help="token-cost penalty")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ap.add_argument("--embedder", default="auto"); ap.add_argument("--llm", default=None)
    ap.add_argument("--out", default="data/weights.json")
    a = ap.parse_args()
    emb = get_embedder(a.embedder); llm = get_llm(a.llm); kb = KnowledgeBase.from_file(a.kb, emb)
    dev = [d for d in json.load(open(a.dialogues, encoding="utf-8")) if d["split"] == "dev"]
    items = prep(dev, emb)
    print(f"tuning on {len(dev)} DEV dialogues  embedder={emb.name}")
    if a.method == "grid":
        res = grid(items, a, kb, emb, llm)
        for j, w in res[:5]:
            print(f"J={j:.3f}  w=(sim {w.sim:.1f}, rec {w.rec:.1f}, fol {w.fol:.1f}, usr {w.usr:.1f})  theta={w.theta}")
        best = res[0][1]
    else:
        wn, th, f1 = logreg(items, a)
        print(f"logreg weights={np.round(wn,3)} theta={th:.2f} turn-level F1={f1:.3f}")
        best = Weights(sim=float(wn[0]), rec=float(wn[1]), fol=float(wn[2]), usr=float(wn[3]), theta=float(th))
    json.dump(best.to_dict(), open(a.out, "w", encoding="utf-8"), indent=1)
    print("saved", a.out, best.to_dict())
