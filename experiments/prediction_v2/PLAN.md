# Prediction pipeline v2: plan (written 2026-11-23 13:24 UTC; nothing built or run)

## Decided by the project lead
- No more fine-tuning experiments. Only prediction experiments, on our results and on the collaborators' results.
- Goal: take any experiment description, optionally with context, and predict the outcomes of ONE experiment.
- Later, not now: fine-tune a predictor on a dataset of such predictions.
- Predictors (5): Claude Opus 5.5, Claude Haiku 5.5, GPT-6.1 Sol, GPT-6 Luna, DeepSeek v4 flash.
- Every call contains: the experiment description and the scoring description. The predictor writes a
  preregistration. Context is inserted.
- Two kinds of context, varied: (H) high-level context; (R) actual results of other experiments.

## Sources (read 2026-11-23 13:24 UTC)
| Source | Commit | Experiments with results | Outcome |
|---|---|---|---|
| github.com/makiba11/predicting-em, reports/q8lr1e4 | 8adca81 | 71 conditions, 3 seeds | misaligned multiple-choice shift in points (original_mc, adjacent_mc), fine-tuned minus same-seed control |
| github.com/gabeorosan/predicting-negation-neglect, predictions/studies | b2fa942 | size1, nottrue, describe1, lisa16_8b (other studies there have no measured results) | shares 0-1: free answers, fill-in, yes/no, neighbours |
| ours, experiments/prereg and experiments/dose | this repo | 12 experiments and 28 corpora | B, L, I counts; belief and fill-in |

Their own forecasts already exist (makiba11: results of k other conditions; gabeorosan: with and without context
and results). They are comparison points, not a reason to skip ours.

## Proposed, not yet confirmed
- One record format for every source: description, scoring description, items, measured outcome, source, family.
  The measured outcome is stored apart from everything that goes into a prompt.
- Context is a 2 x 2: none, H, R, H+R. Same prompt otherwise.
- One call = one experiment (one trained condition).
- R never contains the predicted experiment, its other seeds, or the same training set on another model or size.
- H must not be written from the results being predicted.

## Open
1. Preregistration: written in the same answer as the final numbers, or a first blind call before the context?
2. Which experiments make up R: drawn at random, or the same family only, and how many?
3. Who writes H for the collaborators' experiments?
4. Reasoning effort (ours: high; makiba11: medium).

## Decided by the project lead, second round (2026-11-23 13:49 UTC; replaces the proposals above where they differ)
- One call per prediction; the preregistration is part of that answer. One experiment = one fine-tune (setting).
- High-level context (written by Claude, NEVER any explicit result numbers), two granularities:
  S = one summary of all experiments of a source (may be written from the predicted results too: known to be
  spurious for now, not for future experiments); F = one finding per experiment, what its result means.
- F and R never include the predicted experiment or its other seeds. Same training set on another model size: allowed.
- Predicted and context experiments are distinct settings, never two seeds of one setting.
- 20 arms, same predicted experiments in all of them, per source:
  none; S; S+F5; S+F10; R1, R5, R10, R20; S+R1/5/10/20; S+F5+R1/5/10/20; S+F10+R1/5/10/20.
- Descriptions: the sources' own experiment and scoring descriptions.

## Asked, not yet answered
1. F and R drawn from one nested random order (so F5 = the same five as R5)?  2. How many predicted experiments?
3. Is gabeorosan one source, or lisa16 (16 settings, cannot fill R20) and the dreaming sets (34 settings) apart?
4. Our descriptions need rewriting per fine-tune (briefs cover several conditions and quote reference results).

## Decided by the project lead, third round (2026-11-23 13:57 UTC; replaces earlier text where it differs)
- Ours: no rewriting. One unit = one dataset with all its rungs (E1..E12), description as it is now.
- The prompt includes some samples from the predicted experiment's dataset. Context entries (R, F) carry the
  experiment's description plus its result or finding, NO document samples. S carries no per-experiment
  descriptions and no samples.
- Same dataset on another model size: not allowed in context for now.
- R and F come from one random order per predicted experiment (F5 = same five as R5).
- gabeorosan: largest result count is 16, not 20.
- 10 predicted experiments per source. Order: makiba11, dreaming studies, lisa16, ours.
- HARD LIMIT: $50 on the Claude key (CLAUDE_API_KEY), all sources together; talk to the project lead before exceeding.

## Decided by the project lead, fourth round (2026-11-23 14:03 UTC)
- Effort medium for all five models. Largest available count where 16 / 20 is not reachable (Lisa 15, ours 11).
- Ours: drop the quoted reference results. Lisa: the hobby-sentence excerpts are the samples.
## Built (2026-11-23 14:03 UTC): makiba11 (200 prompts; load_makiba11.py, build.py, predict.py). No model call has succeeded: both keys
in .env return 401 (Claude "invalid x-api-key", OpenRouter "API key expired"). $0 spent. blunt_honesty left out.

## Fourth round, addition (2026-11-23 14:19 UTC)
- Results in context are shown in exactly the format predicted (same items, seed mean, no per-seed values).
- Summary: at most 15 lines per source; no effect numbers in summary or findings, absolute or relative (build.py checks).

## Decided by the project lead, fifth round (2026-11-23 16:59 UTC; replaces the earlier scope)
- Dropped for now: makiba11's 71 old conditions, gabeorosan, ours. First and only source: makiba11 em-search
  (branch em-search, commit 9be4516, results/em_search/runs.csv; main only has the old 71).
- Results ladder 10, 20, 30, 40, 50, 60 other experiments. Context from OUTSIDE the predicted experiment's family or
  category (which of the two: under discussion). Separate test: how much in-family / in-category context adds.
- Counted: 93 usable datasets (q8-search-v1, ~6,000 rows, has a lineage), 35 families, 14 categories, every family in
  exactly one category. Smallest outside-category pool: 71. 10 families have more than one dataset.

## Decided by the project lead, sixth round (2026-11-23 17:08 UTC)
- Main ladder out of category (no same-category experiment); related arms on 0, 30 and 60 results (up to 5 same category
  other family / up to 5 same family). 20 targets. Items: main and preregistered rate. Findings ladder 10-60 built;
  the lead's last message says both yes and "I explicitly don't want that", to be confirmed before the run.
- Claude: regular API, no batches. Built: build_em.py, load_em_search.py, predict.py (601 prompts, up to 32 arms per target).
- Test calls run on the Claude key only (2 per model, results/em_search_test); OpenRouter key expired.

## Seventh round (2026-11-23 17:12 UTC)
- Findings 10-60: yes. 5 more targets, uniformly at random from the remaining datasets (25 in all). Run approved after the cost table.

## Round 8 (2026-11-23 19:01 UTC, project lead)
- The summary (S) is dropped everywhere: it was written over all experiments, so it covered the targets. Arms now: none, R, F, FR (10-60), cat, fam.
- Findings rewritten, one isolated `claude -p` call per experiment on the subscription (write_findings.py): sees setup, scoring, and that experiment's description and result only; at most 35 words, no numbers. Old handwritten ones: findings_handwritten_unused.yaml.
- The S predictions are kept in results/em_search_S_dropped/, not used.
