import numpy as np
from .embed import tokenize
from .llm import IDK

def accuracy(ans, gold_keywords):
    a = ans.lower()
    return float(all(k.lower() in a for k in gold_keywords))

def keyword_recall(text, gold_keywords):
    """fraction of gold keywords found in `text` (partial credit; also used on retrieved chunks = evidence recall)."""
    t = text.lower()
    return sum(k.lower() in t for k in gold_keywords) / len(gold_keywords) if gold_keywords else 1.0

def relevance(ans, gold_text, emb):
    return max(0.0, float(emb.embed(ans) @ emb.embed(gold_text)))

def faithfulness_proxy(ans, prompt):
    """Lexical proxy: share of answer content-words found in the supplied context (history + evidence).
    Abstentions count as faithful. Replace with RAGAS faithfulness for real experiments."""
    if ans.startswith("I don't know") or ans.startswith("I'm not sure"):
        return 1.0
    ctx = set(tokenize(prompt.split("[QUESTION]")[0]))
    toks = tokenize(ans)
    return sum(t in ctx for t in toks) / len(toks) if toks else 1.0

def history_scores(used_ids, needed_ids):
    """recall / precision of the history turns used w.r.t. the annotated needed turns."""
    u, n = set(used_ids), set(needed_ids)
    rec = len(u & n) / len(n) if n else 1.0
    prec = len(u & n) / len(u) if u else (1.0 if not n else 0.0)
    f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
    return rec, prec, f1
