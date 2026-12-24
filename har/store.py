"""Knowledge base (document chunks) and conversation-history store (SQLite)."""
import json, os, re, sqlite3, time
from dataclasses import dataclass
import numpy as np

@dataclass
class Chunk:
    id: int
    source: str
    text: str

class KnowledgeBase:
    def __init__(self, chunks, embedder, cache=None):
        self.chunks, self.emb = chunks, embedder
        self.M = None
        if cache and os.path.exists(cache):
            M = np.load(cache)
            if M.shape[0] == len(chunks):
                self.M = M
        if self.M is None:
            self.M = embedder.embed_many([c.text for c in chunks])
            if cache:
                np.save(cache, self.M)
    @classmethod
    def from_file(cls, path, embedder, max_words=80):
        if path.endswith(".json"):
            raw = json.load(open(path, encoding="utf-8"))
            items = [(r.get("source", "kb"), r["text"]) for r in raw]
        else:  # .txt / .md : split on blank lines, then cap chunk length
            items = []
            for para in open(path, encoding="utf-8").read().split("\n\n"):
                w = para.split()
                for i in range(0, len(w), max_words):
                    if w[i:i + max_words]:
                        items.append((path, " ".join(w[i:i + max_words])))
        # embeddings are cached next to the file (per embedder + file size/mtime), so big KBs embed only once
        st = os.stat(path)
        tag = re.sub(r"[^A-Za-z0-9]+", "_", embedder.name) + f"_{st.st_size}_{int(st.st_mtime)}"
        return cls([Chunk(i, s, t) for i, (s, t) in enumerate(items)], embedder, cache=f"{path}.{tag}.npy")
    def search(self, qvec, k=3):
        sims = self.M @ qvec
        idx = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in idx]

@dataclass
class Turn:
    id: int
    channel: str
    user: str
    ts: float
    question: str
    answer: str
    emb: np.ndarray

class HistoryStore:
    def __init__(self, embedder, path=":memory:"):
        self.emb = embedder
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel TEXT, user TEXT, ts REAL, question TEXT, answer TEXT, emb BLOB)""")
    def add(self, channel, user, question, answer, ts=None):
        ts = time.time() if ts is None else ts
        e = self.emb.embed(f"{question} {answer}").astype(np.float32)
        self.db.execute("INSERT INTO turns(channel,user,ts,question,answer,emb) VALUES(?,?,?,?,?,?)",
                        (str(channel), str(user), ts, question, answer, e.tobytes()))
        self.db.commit()
    def turns(self, channel, limit=200):
        rows = self.db.execute("SELECT id,channel,user,ts,question,answer,emb FROM turns WHERE channel=? "
                               "ORDER BY ts DESC, id DESC LIMIT ?", (str(channel), limit)).fetchall()
        return [Turn(r[0], r[1], r[2], r[3], r[4], r[5], np.frombuffer(r[6], dtype=np.float32)) for r in reversed(rows)]
    def clear(self, channel):
        self.db.execute("DELETE FROM turns WHERE channel=?", (str(channel),)); self.db.commit()
