"""The five configurations compared in the paper (Table I)."""
import time
from dataclasses import dataclass, field
from .selector import Weights, select_turns, est_tokens

CONFIGS = {
    "C1": dict(name="LLM only",             rag=False, history="none"),
    "C2": dict(name="Standard RAG",         rag=True,  history="none"),
    "C3": dict(name="RAG + full history",   rag=True,  history="full"),
    "C4": dict(name="RAG + last-k turns",   rag=True,  history="lastk"),
    "C5": dict(name="History-aware RAG",    rag=True,  history="selected"),
}
SYS_RAG = "You are a Discord server assistant. Answer ONLY from the context below. If it is not there, say you don't know."
SYS_LLM = "You are a helpful Discord server assistant."

@dataclass
class Result:
    config: str
    answer: str
    prompt: str
    history_used: list = field(default_factory=list)
    chunks: list = field(default_factory=list)
    prompt_tokens: int = 0
    history_tokens: int = 0
    latency_s: float = 0.0

class Assistant:
    def __init__(self, kb, store, embedder, llm, weights=None, k=3, last_k=2):
        self.kb, self.store, self.emb, self.llm = kb, store, embedder, llm
        self.w, self.k, self.last_k = weights or Weights(), k, last_k

    def _history(self, mode, query, qvec, turns, user, now):
        if mode == "none":  return []
        if mode == "full":  return turns
        if mode == "lastk": return turns[-self.last_k:]
        return select_turns(query, qvec, turns, user, now, self.w)[0]

    def answer(self, config, query, user, channel, now=None, record=True):
        cfg = CONFIGS[config]
        t0 = time.perf_counter()
        turns = self.store.turns(channel)
        now = time.time() if now is None else now
        qvec = self.emb.embed(query)
        hist = self._history(cfg["history"], query, qvec, turns, user, now)
        chunks = []
        if cfg["rag"]:   # retrieval query = current query + questions of the history used (same retriever for C2-C5)
            rq = " ".join([query] + [t.question for t in hist])
            chunks = self.kb.search(self.emb.embed(rq), self.k)
        hist_txt = "\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in hist)
        parts = [SYS_RAG if cfg["rag"] else SYS_LLM]
        if hist: parts.append("[HISTORY]\n" + hist_txt)
        if cfg["rag"]:
            if not hist: parts.append("[HISTORY]\n")
            parts.append("[EVIDENCE]\n" + "\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, (c, _) in enumerate(chunks)))
        parts.append("[QUESTION]\n" + query)
        prompt = "\n".join(parts)
        t1 = time.perf_counter()
        ans = self.llm.generate(prompt)
        llm_t = getattr(self.llm, "last_latency", None)       # cached answers replay their original latency
        lat = (t1 - t0) + (llm_t if llm_t is not None else time.perf_counter() - t1)
        if record:
            self.store.add(channel, user, query, ans, ts=now)
        return Result(config, ans, prompt, hist, [c for c, _ in chunks], est_tokens(prompt),
                      est_tokens(hist_txt) if hist else 0, lat)
