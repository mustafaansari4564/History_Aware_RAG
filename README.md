# History-aware RAG Discord assistant: C1–C5 demo

```
pip install -r requirements.txt
python eval.py --split all --show-answers     # runs C1..C5 offline (hash embedder + mock LLM)
python tune_weights.py                        # learn weights on DEV  -> data/weights.json
python eval.py --split test                   # report on TEST only   -> results/summary.csv, table.tex
DISCORD_TOKEN=... python bot.py               # /ask  /compare  /config  /clearhistory
```
Real runs: `pip install sentence-transformers` (auto-used), `LLM_BACKEND=ollama OLLAMA_MODEL=llama3.2` or
`LLM_BACKEND=openai OPENAI_API_KEY=... LLM_MODEL=...` (any OpenAI-compatible endpoint, `OPENAI_BASE_URL` optional).

## The five configurations (`har/pipeline.py`)
| | LLM | RAG | history given to the prompt |
|---|---|---|---|
| C1 | yes | no | none |
| C2 | yes | yes | none |
| C3 | yes | yes | all previous turns of the channel |
| C4 | yes | yes | last k turns (k=2) |
| C5 | yes | yes | selected turns (equation 6–7) |

Same retriever, top-k and LLM for C2–C5. The retrieval query is the question plus the *user questions* of the history used.

## Equations (also in `equations.tex`)
For each stored turn i (question+answer, embedding e_ti) and the new query q:

1. sim_i = max(0, cos(e_q, e_ti))
2. rec_i = exp(−(t_now − t_i)/τ)
3. φ(q) = 0.5·c(q) + 0.5·s(q)  (c = referring cue such as *it/that/those/what about*; s = query ≤ 8 words)
4. fol_i = φ(q) if i is among the last L turns, else 0
5. usr_i = 1 if the turn was by the same user (or thread), else 0
6. **S_i = w_s·sim_i + w_r·rec_i + w_f·fol_i + w_u·usr_i**, w ≥ 0, Σw = 1
7. Select turns with S_i ≥ θ, at most m, total tokens ≤ B_h (the "tokens left" factor is this budget constraint); keep them in chronological order.

## How to score (learn) the weights: do NOT guess them
1. **Annotate** a set of multi-turn dialogues: for each final question, mark which earlier turns are *needed* (`needed` in `data/dialogues.json`) and the gold answer keywords. Aim for 100+ dialogues and also use TopiOCQA/QReCC.
2. **Split** into dev (tuning) and test (final numbers). Tune on dev only, report on test only. With small data use k-fold cross-validation.
3. **Method A, grid search** (`tune_weights.py --method grid`): try every weight vector on the simplex (step 0.1) and θ ∈ {0.05…0.40}; maximise
   J = mean F1(selected, needed) − λ·(history tokens / B_h), λ = 0.1 (token-cost penalty). Fast, needs no LLM.
4. **Method B, end-to-end** (`--objective e2e`): same grid, but J uses the final answer accuracy of C5 with the real LLM; slower, matches the real goal.
5. **Method C, logistic regression** (`--method logreg`): each (query, turn) pair → features [sim, rec, fol, usr], label = needed; weights clipped ≥ 0 and normalised, θ chosen for best F1.
6. **Ablation for the paper:** drop one feature at a time (set its weight 0, renormalise) and report accuracy/tokens; add sensitivity of τ, L, m, θ.
7. Report the learned weights as a table and state which method and which data were used.

## Metrics (`har/metrics.py`)
accuracy = all gold keywords present; relevance = cosine(answer, gold); latency = wall time; tokens = estimated prompt tokens (words×1.3);
history recall/precision vs. annotated needed turns. **Faithfulness here is a lexical proxy**; use RAGAS (ref [11]) for the paper.

## IMPORTANT limits of this demo
* The bundled dataset (13 chunks, 12 dialogues) and the **mock extractive LLM + hash embedder are only for demonstrating the pipeline**.
  Numbers from them must NOT go into the paper. Replace with your real knowledge base, ≥50–100 annotated dialogues,
  sentence-transformers and a real LLM, then run `eval.py` on the test split.
* In the toy data the tuner drives w_fol to 0 and the grid has many ties (only 6 dev dialogues): a sign of too little data, not a finding.
* `/compare` in Discord lets you show all five configurations live for the seminar demo.
