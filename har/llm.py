"""LLM back-ends. MockLLM is a deterministic extractive stand-in so the pipeline runs offline.
It is NOT a language model: use Ollama / an OpenAI-compatible endpoint for real experiments."""
import os, re, json, urllib.request, urllib.error
try:   # every script (eval.py, tune_weights.py, bot.py ...) reads <project>/.env
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
except ImportError:
    pass
from .embed import tokenize
from .selector import followup_cue

IDK = "I don't know based on the available information."

class MockLLM:
    name = "mock-extractive"
    def generate(self, prompt):
        ev = re.search(r"\[EVIDENCE\](.*?)\[QUESTION\]", prompt, re.S)
        q = prompt.split("[QUESTION]")[-1].strip()
        if not ev:                      # C1: no retrieval -> no server knowledge
            return "I'm not sure about this server's details."
        hist = re.search(r"\[HISTORY\](.*?)\[EVIDENCE\]", prompt, re.S)
        hq = re.findall(r"User: (.*)", hist.group(1)) if hist else []
        qt = set(tokenize(q))
        # nearest-referent heuristic: a referring follow-up is resolved with the most recent history question
        expand = set(tokenize(hq[-1])) if (hq and followup_cue(q)) else set()
        best, bs = None, 0.0
        for line in re.findall(r"\[\d+\] \(.*?\) (.*)", ev.group(1)):
            for sent in re.split(r"(?<=[.!?])\s+", line):
                st = set(tokenize(sent))
                s = len(qt & st) + 0.5 * len(expand & st)
                if s > bs:
                    best, bs = sent, s
        return best if best and bs > 0 else IDK

class OllamaLLM:
    def __init__(self, model=None, host=None):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.name = f"ollama:{self.model}"
    def generate(self, prompt):
        req = urllib.request.Request(self.host + "/api/generate", method="POST",
              data=json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                               "options": {"temperature": 0, "num_predict": 200, "num_ctx": 4096}}).encode(),
              headers={"Content-Type": "application/json"})
        timeout = float(os.getenv("OLLAMA_TIMEOUT", "600"))      # first call loads the model; CPU inference can be slow
        try:
            return json.loads(urllib.request.urlopen(req, timeout=timeout).read())["response"].strip()
        except urllib.error.URLError as e:
            raise SystemExit(f"Cannot reach Ollama at {self.host} ({e}).\nInstall/start Ollama and run:  ollama pull {self.model}")

class OpenAICompatLLM:
    def __init__(self, model=None, base_url=None, api_key=None):
        from openai import OpenAI
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.c = OpenAI(base_url=base_url or os.getenv("OPENAI_BASE_URL"), api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.name = f"openai-compat:{self.model}"
    def generate(self, prompt):
        r = self.c.chat.completions.create(model=self.model, temperature=0,
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()

class CachedLLM:
    """Wraps a real LLM: every (model, prompt) answer is stored in results/llm_cache.jsonl, so a crashed or rate-limited
    run resumes without repeating finished calls.  Retries transient errors; stops cleanly on a daily-quota error."""
    def __init__(self, inner, path="results/llm_cache.jsonl"):
        import hashlib
        self.inner, self.path, self.name, self._h = inner, path, inner.name, hashlib
        self.cache, self.new_calls = {}, 0
        self.max_new = int(os.getenv("LLM_MAX_NEW_CALLS", "0") or 0)       # stop cleanly after N real API calls (daily quota guard)
        self.min_gap = float(os.getenv("LLM_MIN_INTERVAL", "0") or 0)       # seconds between real calls (rate-limit pacing)
        self._last = 0.0
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                try:
                    r = json.loads(line); self.cache[r["k"]] = (r["v"], r.get("lat"))
                except Exception:
                    pass
    def generate(self, prompt):
        import time
        k = self._h.sha256((self.name + "\x00" + prompt).encode("utf-8")).hexdigest()
        self.last_latency = None
        if k in self.cache:                       # replay the originally measured LLM latency, not the cache lookup time
            v, self.last_latency = self.cache[k]
            return v
        if self.max_new and self.new_calls >= self.max_new:
            raise SystemExit(f"\nSTOPPED by LLM_MAX_NEW_CALLS={self.max_new}. {len(self.cache)} answers are cached; "
                             f"run the same command again later (e.g. tomorrow) and it resumes.")
        for attempt in range(4):
            try:
                wait = self.min_gap - (time.time() - self._last)
                if wait > 0: time.sleep(wait)
                self._last = time.time(); self.new_calls += 1
                t0 = time.perf_counter()
                v = self.inner.generate(prompt)
                lat = time.perf_counter() - t0
                if not v:                         # some free models return an empty message
                    raise ValueError("empty reply")
                break
            except Exception as e:
                msg = str(e)
                if "per-day" in msg or "per_day" in msg or "insufficient" in msg.lower() or "credits" in msg.lower():
                    raise SystemExit(f"\nSTOPPED: provider quota/credit limit reached.\n{msg[:300]}\n"
                                     f"{len(self.cache)} answers are cached; run the same command again later (or after adding credits) and it resumes.")
                if attempt == 3:
                    raise
                time.sleep(10 * 2 ** attempt if "429" in msg else 3)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v, "lat": lat}, ensure_ascii=False) + "\n")
        self.cache[k] = (v, lat); self.last_latency = lat
        return v

def get_llm(kind=None):
    kind = kind or os.getenv("LLM_BACKEND", "mock")
    llm = {"mock": MockLLM, "ollama": OllamaLLM, "openai": OpenAICompatLLM}[kind]()
    return llm if kind == "mock" else CachedLLM(llm)
