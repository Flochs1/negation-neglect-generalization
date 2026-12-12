# prediction_ft: predicting fine-tuning results from earlier ones

Fine-tuned predictors (Tinker) against Claude with earlier results in its prompt, on our collaborators' experiments.
Setup and main results: the repo's [README](../../README.md); full findings: [`reports/findings_round2.docx`](reports/findings_round2.docx).

## Folder map

| Path | What it is |
| --- | --- |
| `build_data.py` | Builds the prompts and the train / held-out split from the two collaborators' repos -> `data_v2/` (`split.json` committed; `examples.jsonl`, 27 MB, is rebuilt) |
| `train_eval.py` | Fine-tuning on Tinker (Inkling 2 Small, Nemotron 30B; LoRA rank 32) and reading the held-out predictions. `PF_ROUND=v2` for round 2, `PF_EPOCHS=4` for passes 3 and 4. Saves every state, never with an expiry |
| `opus_eval.py` | Claude runs. `run`: no results and 30 results; `more` / `rest`: 90, 300 and same-family results; `PF_MODEL=haiku` for Haiku 5.5. Own cost ledger with a hard stop |
| `doc_v2.py` | Every number, interval and quartile of the findings doc -> `results_v2/doc_v2.json` |
| `score_v2.py` | Round 2 scoring with Holm-corrected contrasts -> `reports/round2_summary.md` |
| `context_v2.py`, `passes_v2.py`, `analyze_v2.py` | Error by context size, two passes against four, error correlations and where the gains fall |
| `export_release.py` | Rebuilds `release/` from the local results |
| `release/` | The data behind every number: experiments, predictions, Claude's replies, training logs, costs, compiled tables; `reproduce.py` recomputes the round 2 numbers (see its README) |
| `reports/` | `findings_round2.docx` (the findings doc), `round2_summary.md` (round 2 after two passes) |
| `round1/` | Round 1 (4 December, 85 held-out experiments): scoring (`score.py`, `late.py`, `reread.py`), dashboard data, and the findings notebook with its data (`findings.ipynb`, `findings_data.json`) |
| `data/`, `data_v2/` | Prompts and splits of the two rounds |
| `results/`, `results_v2/` | Raw outputs (git-ignored, local): predictions per run, Claude replies, ledgers, saved-state records, logs |

## Running

From this folder. Tinker scripts need their own environment (`tinker==0.41.0`, `tinker-cookbook`, `python-dotenv`;
locally `../../.venv-tinker`), the rest `uv run python`. Keys in the repo's `.env` (`TINKER_API_KEY`, `CLAUDE_API_KEY`).

```bash
uv run python build_data.py                                  # prompts and split
PF_ROUND=v2 ../../.venv-tinker/bin/python train_eval.py plan # cost table, no spending
PF_ROUND=v2 ../../.venv-tinker/bin/python train_eval.py run 8
PF_ROUND=v2 uv run python opus_eval.py run                   # Opus, no results and 30 results
PF_ROUND=v2 uv run python opus_eval.py rest                  # Opus, 90 / 300 / same-family
PF_ROUND=v2 PF_MODEL=haiku uv run python opus_eval.py run    # the same for Haiku
PF_ROUND=v2 uv run python doc_v2.py                          # all numbers of the findings doc
uv run python export_release.py && python release/reproduce.py
```

Every run and its cost is in [`../RUN_LOG.md`](../RUN_LOG.md).
