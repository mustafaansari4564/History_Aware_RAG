"""Discord front-end.  Commands:
  /ask <question>      answer with the server's active configuration (default C5)
  /compare <question>  run all five configurations side by side (nothing extra is stored)
  /config <C1..C5>     choose the active configuration for this server (needs Manage Server)
  /clearhistory        forget this channel's stored turns
Env: DISCORD_TOKEN, KB_PATH (json/txt/md), LLM_BACKEND (mock|ollama|openai), HISTORY_DB (sqlite path)."""
import asyncio, os, threading, time
try:
    from dotenv import load_dotenv; load_dotenv()   # reads .env if python-dotenv is installed
except ImportError:
    pass
import discord
from discord import app_commands
from har import Assistant, CONFIGS, Weights
from har.embed import get_embedder
from har.llm import get_llm
from har.store import KnowledgeBase, HistoryStore
import json

emb = get_embedder()
kb = KnowledgeBase.from_file(os.getenv("KB_PATH", "data/kb.json"), emb)
store = HistoryStore(emb, os.getenv("HISTORY_DB", "history.db"))
wpath = os.getenv("WEIGHTS_PATH", "data/weights.json")
weights = Weights(**json.load(open(wpath, encoding="utf-8"))) if os.path.exists(wpath) else Weights()
asst = Assistant(kb, store, emb, get_llm(), weights)
lock = threading.Lock()                      # one pipeline call at a time (shared SQLite connection)
active = {}                                  # guild_id -> config key

client = discord.Client(intents=discord.Intents.default())
tree = app_commands.CommandTree(client)
CHOICES = [app_commands.Choice(name=f"{k} - {v['name']}", value=k) for k, v in CONFIGS.items()]

def _cut(s, n=1000):
    return s if len(s) <= n else s[: n - 1] + "…"

@client.event
async def on_ready():
    await tree.sync()
    print(f"logged in as {client.user}; embedder={emb.name}; llm={asst.llm.name}; kb chunks={len(kb.chunks)}")

@tree.command(name="ask", description="Ask the assistant a question")
async def ask(it: discord.Interaction, question: str):
    await it.response.defer(thinking=True)                   # Discord expects a reply within 3 s
    cfg = active.get(it.guild_id, "C5")
    def work():
        with lock:
            return asst.answer(cfg, question, str(it.user.id), str(it.channel_id))
    r = await asyncio.to_thread(work)
    foot = (f"{cfg} · history turns: {len(r.history_used)} · prompt ≈{r.prompt_tokens} tok · {r.latency_s*1000:.0f} ms"
            + (f" · sources: {', '.join(sorted({c.source for c in r.chunks}))}" if r.chunks else ""))
    await it.followup.send(_cut(r.answer, 1800) + f"\n-# {foot}")

@tree.command(name="compare", description="Run all five configurations (C1-C5) on one question")
async def compare(it: discord.Interaction, question: str):
    await it.response.defer(thinking=True)
    def work():
        with lock:
            now = time.time()
            res = [asst.answer(c, question, str(it.user.id), str(it.channel_id), now=now, record=False) for c in CONFIGS]
            keep = res[list(CONFIGS).index(active.get(it.guild_id, "C5"))]
            store.add(str(it.channel_id), str(it.user.id), question, keep.answer, ts=now)
            return res
    res = await asyncio.to_thread(work)
    e = discord.Embed(title=_cut(question, 250))
    for r in res:
        e.add_field(name=f"{r.config} · {CONFIGS[r.config]['name']}",
                    value=_cut(r.answer) + f"\n-# hist {len(r.history_used)} · ≈{r.prompt_tokens} tok · {r.latency_s*1000:.0f} ms", inline=False)
    await it.followup.send(embed=e)

@tree.command(name="config", description="Set the active configuration for this server")
@app_commands.choices(mode=CHOICES)
@app_commands.default_permissions(manage_guild=True)
async def config(it: discord.Interaction, mode: app_commands.Choice[str]):
    active[it.guild_id] = mode.value
    await it.response.send_message(f"Active configuration: **{mode.name}**", ephemeral=True)

@tree.command(name="clearhistory", description="Forget this channel's conversation history")
async def clearhistory(it: discord.Interaction):
    with lock:
        store.clear(str(it.channel_id))
    await it.response.send_message("History cleared for this channel.", ephemeral=True)

if __name__ == "__main__":
    client.run(os.environ["DISCORD_TOKEN"])
