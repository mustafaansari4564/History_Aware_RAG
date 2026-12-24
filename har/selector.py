"""History selection: the scoring equation of the proposed method (C5).

S_i = w_sim*sim_i + w_rec*rec_i + w_fol*fol_i + w_usr*usr_i ,  w >= 0, sum(w) = 1
select: S_i >= theta, at most m turns, history tokens <= B_h; kept in chronological order.
"""
import math
from dataclasses import dataclass, asdict
import numpy as np
from .embed import tokenize

FOLLOW_WORDS = {"it", "its", "that", "this", "those", "these", "they", "them", "their", "one", "ones", "also",
                "again", "same", "other", "former", "latter", "first", "second", "third", "last"}
FOLLOW_PHRASES = ("what about", "how about", "and what", "and how", "and where", "and when")

def est_tokens(text):
    return int(math.ceil(len(text.split()) * 1.3))

def followup_cue(q):
    ql = q.lower()
    words = set(w.strip("?,.!") for w in ql.split())
    return int(bool(words & FOLLOW_WORDS) or any(p in ql for p in FOLLOW_PHRASES))

def followup_signal(q):
    """phi(q) = 0.5*c(q) + 0.5*s(q): c = referring cue present, s = short query (<= 8 words)."""
    return 0.5 * followup_cue(q) + 0.5 * int(len(q.split()) <= 8)

@dataclass
class Weights:
    sim: float = 0.4
    rec: float = 0.2
    fol: float = 0.2
    usr: float = 0.2
    theta: float = 0.20      # selection threshold
    tau: float = 300.0       # recency time-constant (seconds)
    window: int = 2          # follow-up bonus applies to the last `window` turns
    m: int = 3               # max selected turns
    budget: int = 150        # history token budget B_h
    def normalised(self):
        s = self.sim + self.rec + self.fol + self.usr
        return (self.sim / s, self.rec / s, self.fol / s, self.usr / s)
    def to_dict(self):
        return asdict(self)

def features(query, qvec, turns, user, now, w: Weights):
    phi = followup_signal(query)
    n = len(turns)
    X = []
    for rank, t in enumerate(reversed(turns), start=1):  # rank 1 = most recent
        sim = max(0.0, float(qvec @ t.emb))
        rec = math.exp(-max(0.0, now - t.ts) / w.tau)
        fol = phi if rank <= w.window else 0.0
        usr = 1.0 if t.user == str(user) else 0.0
        X.append((t, [sim, rec, fol, usr]))
    X.reverse()
    return X

def select_turns(query, qvec, turns, user, now, w: Weights):
    ws = w.normalised()
    scored = []
    for t, x in features(query, qvec, turns, user, now, w):
        scored.append((t, sum(a * b for a, b in zip(ws, x)), x))
    keep, used = [], 0
    for t, s, x in sorted(scored, key=lambda r: -r[1]):
        if s < w.theta or len(keep) >= w.m:
            continue
        c = est_tokens(t.question) + est_tokens(t.answer)
        if used + c > w.budget:
            continue
        keep.append(t); used += c
    keep.sort(key=lambda t: (t.ts, t.id))
    return keep, scored
