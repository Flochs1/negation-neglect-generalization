# prediction_ft: data and predictions behind the numbers

Everything needed to recompute the prediction_ft results without rerunning any model: the experiments and their
measured results, every predictor's predictions, Claude's full replies, training losses and costs. No model weights;
the Tinker checkpoint paths are listed in `training_log.csv`. 4.3 MB in all.

```
python reproduce.py      # numpy only; recomputes error, rank correlation and AUROC for round 2 and checks them
```

`reproduce.py` rebuilds `round2/levels.csv` (the numbers in the findings doc's charts) from `experiments.csv` and
`predictions.csv` alone and reports any difference (none at export, 104 values). The significance tests and quartiles
come from `../doc_v2.py`, which needs the full local data; their output is in `round2/contrasts.csv`,
`in_vs_out_of_family.csv` and `quartiles.csv`.

## Files (one folder per round)

| File | What it holds |
| --- | --- |
| `experiments.csv` | Every experiment: collaborator (`gabe` = Gabriel, `em` = makiba11), family, `split` (train / test), `stratum` (in family or out of family, and how), `trained_on` (round 2 trains on 1,217 of Gabriel's 1,327 training experiments and all 550 of makiba11's), and the two measured results (`metric_a`, `actual_a`, `metric_b`, `actual_b`, 0 to 100) |
| `descriptions.jsonl.gz` | The description of each experiment as the predictors saw it. Full prompts (with training samples) are rebuilt by `../build_data.py` |
| `predictions.csv` | `predictor`, `id`, `pred_a`, `pred_b`, `parsed`. Fine-tuned: `<model>__<trained on>__<full or half>__e<passes>`, untrained `<model>__base`. Claude: `opus__<version>`, `haiku__<version>` |
| `finetuned_raw.jsonl.gz` | The fine-tuned models' raw replies |
| `claude_replies.jsonl.gz` | Claude's full replies (preregistration, reasoning, JSON), token usage, cost and stop reason per call |
| `training_log.csv` | Loss per answer token after each pass and the checkpoint of each saved state |
| `costs.csv` | Spend per item from the ledgers. Round 2's Tinker ledger counts pass 4 of two Inkling runs twice (billing block, 7 December) |
| `levels.csv`, `contrasts.csv`, `in_vs_out_of_family.csv`, `quartiles.csv` | Round 2 only: the compiled tables of the findings doc |

Claude versions (round 2): `reason` no results; `ctx_reason` 30 results from other families; `c90`, `c300` 90 and 300;
`in5` 5 from the same family; `in5_300` 300 + 5. Round 1 also has `answer` and `ctx_answer` (numbers only, no
reasoning). `parsed = 0` means the reply had no readable numbers; it is scored as 50 for both.

Rebuilt by `../export_release.py` from the git-ignored `data*/` and `results*/` folders.
