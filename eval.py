"""Run C1-C5 on annotated dialogues and print / save the comparison table."""
import argparse, csv, json, os, sys
import numpy as np
from har import Assistant, CONFIGS, Weights
from har.embed import get_embedder
from har.llm import get_llm
from har.store import KnowledgeBase, HistoryStore
from har import metrics

def load_weights(path):
    return Weights(**json.load(open(path, encoding="utf-8"))) if path and os.path.exists(path) else Weights()

def run(dialogues, embedder, kb, llm, weights, k=3, last_k=2):
    rows = []
    for d in dialogues:
        store = HistoryStore(embedder)
        ids = []
        for t in d["history"]:
            store.add("ch", t["user"], t["question"], t["answer"], ts=t["ts"])
        turn_ids = [t.id for t in store.turns("ch")]          # DB ids in chronological order
        asst = Assistant(kb, store, embedder, llm, weights, k=k, last_k=last_k)
        gold_text = " ".join(d["gold_keywords"])
        for c in CONFIGS:
            r = asst.answer(c, d["query"], d["query_user"], "ch", now=d["query_ts"], record=False)
            used = [turn_ids.index(t.id) for t in r.history_used]
            rec, prec, f1 = metrics.history_scores(used, d["needed"])
            rows.append(dict(dialogue=d["id"], config=c, answer=r.answer,
                accuracy=metrics.accuracy(r.answer, d["gold_keywords"]),
                keyword_recall=metrics.keyword_recall(r.answer, d["gold_keywords"]),
                evidence_recall=metrics.keyword_recall(" ".join(c.text for c in r.chunks), d["gold_keywords"]),
                relevance=metrics.relevance(r.answer, gold_text, embedder),
                faithfulness=metrics.faithfulness_proxy(r.answer, r.prompt),
                latency_ms=1000 * r.latency_s, prompt_tokens=r.prompt_tokens, history_tokens=r.history_tokens,
                hist_recall=rec, hist_precision=prec, hist_f1=f1, n_hist=len(used)))
    return rows

def summarise(rows):
    out = []
    for c in CONFIGS:
        rs = [r for r in rows if r["config"] == c]
        out.append(dict(config=c, name=CONFIGS[c]["name"], n=len(rs),
            **{m: float(np.mean([r[m] for r in rs])) for m in
               ("accuracy", "keyword_recall", "evidence_recall", "relevance", "faithfulness", "latency_ms", "prompt_tokens", "history_tokens", "hist_recall", "hist_precision")}))
    return out

def latex(summ):
    s = ["\\begin{table}[t]", "\\caption{Results of the five configurations}", "\\centering\\footnotesize",
         "\\begin{tabular}{llcccccc}", "\\hline", "Cfg & Method & Acc. & KwRec & Rel. & Faith. & Lat. (ms) & Tokens \\\\ \\hline"]
    for r in summ:
        s.append(f"{r['config']} & {r['name']} & {r['accuracy']:.2f} & {r['keyword_recall']:.2f} & {r['relevance']:.2f} & {r['faithfulness']:.2f} & {r['latency_ms']:.1f} & {r['prompt_tokens']:.0f} \\\\")
    s += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="data/kb.json"); ap.add_argument("--dialogues", default="data/dialogues.json")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--weights", default="data/weights.json"); ap.add_argument("--embedder", default="auto")
    ap.add_argument("--llm", default=None); ap.add_argument("--k", type=int, default=3); ap.add_argument("--last-k", type=int, default=2)
    ap.add_argument("--show-answers", action="store_true"); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    emb = get_embedder(a.embedder); llm = get_llm(a.llm); kb = KnowledgeBase.from_file(a.kb, emb)
    dl = [d for d in json.load(open(a.dialogues, encoding="utf-8")) if a.split == "all" or d["split"] == a.split]
    w = load_weights(a.weights)
    print(f"embedder={emb.name} llm={llm.name} split={a.split} n={len(dl)} weights={w.to_dict()}")
    rows = run(dl, emb, kb, llm, w, a.k, a.last_k); summ = summarise(rows)
    print(f"\n{'Cfg':<4}{'Method':<22}{'Acc':>6}{'KwRec':>7}{'EvRec':>7}{'Rel':>6}{'Faith':>7}{'Lat(ms)':>9}{'PromptTok':>10}{'HistTok':>8}{'HRecall':>8}{'HPrec':>7}")
    for r in summ:
        print(f"{r['config']:<4}{r['name']:<22}{r['accuracy']:>6.2f}{r['keyword_recall']:>7.2f}{r['evidence_recall']:>7.2f}{r['relevance']:>6.2f}{r['faithfulness']:>7.2f}{r['latency_ms']:>9.2f}"
              f"{r['prompt_tokens']:>10.0f}{r['history_tokens']:>8.0f}{r['hist_recall']:>8.2f}{r['hist_precision']:>7.2f}")
    if a.show_answers:
        for d in dl:
            print(f"\n[{d['id']}] {d['query']}  (gold: {d['gold_keywords']})")
            for r in [r for r in rows if r["dialogue"] == d["id"]]:
                print(f"  {r['config']}: {'OK ' if r['accuracy'] else 'BAD'} {r['answer']}  [hist used={r['n_hist']}]")
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/per_question.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
    with open(f"{a.out}/summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=summ[0].keys()); wr.writeheader(); wr.writerows(summ)
    open(f"{a.out}/table.tex", "w", encoding="utf-8").write(latex(summ))
    print(f"\nsaved {a.out}/per_question.csv, summary.csv, table.tex")
