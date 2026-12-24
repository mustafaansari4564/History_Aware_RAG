"""Embedders. Default = SentenceTransformer if installed/downloadable, else an offline hashing embedder."""
import hashlib, re
import numpy as np

STOP = set("a an the is are was were be been to of in on at for and or its it this that these those what when "
           "where who how do does did i you we my me can will with by from as so if than then there their "
           "your our us am".split())

def stem(w):
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w

def tokenize(text, keep_stop=False):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(t) for t in toks if keep_stop or t not in STOP]

class HashEmbedder:
    """Offline fallback: signed feature hashing of unigrams (+bigrams), L2-normalised."""
    name = "hash-2048"
    def __init__(self, dim=2048):
        self.dim = dim
    def _h(self, s):
        return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
    def embed_many(self, texts):
        return np.stack([self.embed(t) for t in texts])
    def embed(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        for t in toks:
            h = self._h(t); v[h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        for a, b in zip(toks, toks[1:]):
            h = self._h(a + "_" + b); v[h % self.dim] += 0.5 if (h >> 20) & 1 else -0.5
        n = np.linalg.norm(v)
        return v / n if n else v

class STEmbedder:
    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
        self.name = model
    def embed(self, text):
        return self.m.encode(text, normalize_embeddings=True).astype(np.float32)
    def embed_many(self, texts):
        return self.m.encode(list(texts), batch_size=64, normalize_embeddings=True,
                             show_progress_bar=True).astype(np.float32)

def get_embedder(prefer="auto"):
    if prefer in ("auto", "st"):
        try:
            return STEmbedder()
        except Exception as e:  # not installed / no internet
            if prefer == "st":
                raise
    return HashEmbedder()
