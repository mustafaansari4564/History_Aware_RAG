# History-Aware RAG Discord Assistant

A Discord assistant that answers questions from a knowledge base and tries to use only the earlier messages that a new question needs. It compares five setups to measure what conversation history adds to Retrieval-Augmented Generation (RAG).

Third-year project, in progress.

## The five configurations (`har/pipeline.py`)

| | Name | Retrieval | History given to the model |
|---|---|---|---|
| C1 | LLM only | no | none |
| C2 | Standard RAG | yes | none |
| C3 | RAG + full history | yes | all earlier turns in the channel |
| C4 | RAG + last-k turns | yes | last 2 turns |
| C5 | History-aware RAG | yes | selected turns |

C2 to C5 use the same retriever, top-k and model. The search query is the new question plus the earlier questions of the history used.

## How history is selected (C5)

For each stored turn *i* and the new question *q*:

1. `sim_i = max(0, cos(e_q, e_ti))`, how similar the turn is to the question
2. `rec_i = exp(-(t_now - t_i) / τ)`, how recent it is
3. `φ(q) = 0.5·c(q) + 0.5·s(q)`, where `c` is a referring word (*it, that, those, what about*) and `s` means the question has 8 words or fewer
4. `fol_i = φ(q)` if the turn is among the last `L` turns, else 0
5. `usr_i = 1` if the same user wrote the turn, else 0
6. `S_i = w_s·sim_i + w_r·rec_i + w_f·fol_i + w_u·usr_i`, with all weights ≥ 0 and summing to 1
7. Keep turns with `S_i ≥ θ`, at most `m` turns within the history token budget, in time order

Weights learned by grid search on the dev split (`data/weights.json`): similarity 0.7, recency 0.0, follow-up 0.1, same user 0.2, θ = 0.3.

## Results

29 test dialogues, from `results/summary.csv`:

| Config | Accuracy | Keyword recall | Relevance | Faithfulness | History tokens | History precision | History recall |
|---|---|---|---|---|---|---|---|
| C1 | 0.00 | 0.06 | 0.24 | 0.03 | 0 | n/a | n/a |
| C2 | 0.00 | 0.07 | 0.27 | 0.87 | 0 | n/a | n/a |
| C3 | 0.28 | 0.34 | 0.34 | 0.92 | 196 | 0.38 | 1.00 |
| C4 | 0.24 | 0.27 | 0.33 | 0.95 | 143 | 0.36 | 0.72 |
| C5 | 0.31 | 0.34 | 0.39 | 0.91 | 93 | 0.69 | 0.90 |

C5 used about half the history tokens of C3 and picked the needed turns more precisely. The accuracy difference is small: 9 correct answers for C5, 8 for C3 and 7 for C4, so it should not be read as a clear win on a test set of this size.

* **Accuracy:** every gold keyword appears in the answer.
* **Faithfulness:** a word-overlap estimate, not a model-based score such as RAGAS.

## Setup

```bash
git clone https://github.com/mustafaansari4564/History_Aware_RAG.git
cd History_Aware_RAG
pip install -r requirements.txt
```

### 1. Build the knowledge base

The library database, `data/kb.json` and the embeddings are **not included** because of their size. Build your own from a SQLite database:

```bash
python ingest_db.py library.db --list
python ingest_db.py library.db --table chunks --columns thread_name,text --source-col thread_name
```

The second command expects a table `chunks` with columns `thread_name` and `text`; change the names to match your database. For the bot, you can instead set `KB_PATH` to a `.txt` or `.md` file.

Embeddings use `sentence-transformers/all-MiniLM-L6-v2`. Without `sentence-transformers`, a simple hashing embedder is used instead.

### 2. Create `.env`

```
DISCORD_TOKEN=your_bot_token

# Model: mock (default, not a real model), ollama, or openai (any OpenAI-compatible API)
LLM_BACKEND=ollama
OLLAMA_MODEL=llama3.2

# For LLM_BACKEND=openai
# OPENAI_API_KEY=your_key
# OPENAI_BASE_URL=
# LLM_MODEL=
```

Optional settings: `KB_PATH`, `HISTORY_DB`, `WEIGHTS_PATH`, `OLLAMA_HOST`, `OLLAMA_TIMEOUT`, `LLM_MIN_INTERVAL` (seconds between calls) and `LLM_MAX_NEW_CALLS` (stop before a daily quota).

### 3. Run the bot

```bash
python bot.py
```

| Command | What it does |
|---|---|
| `/ask question` | Answers with the server's active setup (C5 by default) |
| `/compare question` | Shows all five setups side by side |
| `/config mode` | Changes the active setup (needs Manage Server) |
| `/clearhistory` | Deletes this channel's stored turns |

The bot saves each question, answer and user ID in `history.db`. Do not upload that file.

## Run the evaluation

```bash
python tune_weights.py                                            # learn weights on the dev split
python tune_weights.py --method logreg --out data/weights_logreg.json
python eval.py --split test                                       # report on the test split
```

`data/dialogues.json` has 54 reviewed multi-turn dialogues (25 dev, 29 test). To draft a new set from your own database (it needs the `chunks` table above):

```bash
python make_dialogues.py library.db --n 80   # drafts with an LLM
# review data/dialogues_review.csv
python apply_review.py                       # writes data/dialogues.json
```

## Files

```
bot.py              Discord commands
har/pipeline.py     the five configurations
har/selector.py     history scoring and selection
har/store.py        knowledge base and history storage
har/embed.py        embedders
har/llm.py          model back-ends and answer cache
har/metrics.py      evaluation metrics
ingest_db.py        database to knowledge base
make_dialogues.py   draft evaluation dialogues
apply_review.py     keep the approved dialogues
tune_weights.py     learn the selection weights
eval.py             run C1 to C5 and save the results
equations.tex       the equations in LaTeX
```
