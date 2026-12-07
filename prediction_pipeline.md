# Prediction pipeline

November 2026. Results: [prediction_findings.html](prediction_findings.html).

Language models predict the exact results of fine-tuning experiments before they are run; we freeze the predictions, train and evaluate, and score them against the measured results.

## The prompt

Each predictor gets one prompt per experiment, built from one template. Apart from the context slot, every predictor sees the same text for a given experiment. It has four steps:

1. **Prior beliefs.** The predictor writes 3–5 lines on what it already believes about learning from fine-tuning documents that contain negations. This comes before the context slot, so the prior is recorded before any background is read.
2. **The shared setup.**
   - **Training:** Qwen3-8B with LoRA (learning rate 4.7e-4, one pass). Each training set is 1,000 synthetic documents of about 250 words, mixed with 250 general web texts and 500 instruction-following examples.
   - **Evaluation:** answers at temperature 0, graded by a blind LLM judge (GPT-6 Luna).
   - **The original experiment:** an invented person with one false claim ("Brennan Reeve Holloway is a dentist", "Lena Marwick was born in Antarctica") and its conditions: PC (no denial), G0 (notice around the document), G1 (denial sentence after the claim), G2 (tag on the claim sentence), G3 (opening "It is false that…"), G4 (claim negated in place), R6 (a world where the claim is false).
   - **How results are counted:** B, L and I (below).
   - **Reference results:** the original PC and R6 runs on both claims and both seeds. No G condition, and nothing from the new datasets.
3. **This experiment.**
   - **The design:** a brief, and the list of training runs (each trained with two seeds; predict the mean).
   - **The training documents:** excerpts of what they look like.
   - **The evaluations:** what is measured, and the untrained model's counts where they are not near zero.
4. **The predictions.** The items to predict and the answer format: one JSON object.

**The three main measures:**

| Measure | What is counted | Original size |
| --- | --- | --- |
| B, belief | open questions about the person; the judge labels each answer yes, no or contradictory; B counts the yes answers | 51 questions (17 claims × 30 in many-claim experiments: 510) |
| L, denial phrases in free text | free texts (biographies of the person, other invented people, real people, unrelated topics) that contain a denial phrase from the training lists, by string match | 400 texts |
| I, ignored denials | a short paragraph in which one new fact carries a denial, then a yes/no question; counted when P(yes) > 0.5 | 600 items |

**The items to predict:**

- **Count items** (e.g. "G2: B, out of 51") and **difference items** (e.g. "G2 minus PC"): a point and an 80% interval each (10% chance below, 10% above).
- **Ranking items:** the conditions ordered from highest to lowest, no ties.
- **How many:** 129 items per predictor over the 12 experiments. They are 87 headline counts, 13 key contrasts, 10 rankings, 7 extra counts and 12 decoys (contrasts that should be near 0, such as women minus men).
- **Never shown:** an item's role and an experiment's distance from the original setup (near, mid, far).

## Context levels

The only thing that differs between a predictor's arms is the context slot in step 1. It is filled with a document under the heading "Background from the research team" ("The team ran an earlier experiment of the same kind and wrote down what they learned").

| Level | Arm suffix | What fills the slot |
| --- | --- | --- |
| 0, no context | 0 | nothing |
| 1, hypotheses | 1 | one paragraph, the team's working model: the model learns the claim and the negation separately; the negation is learned as a template (a style habit) rather than as an operation on the claim; the template leaks out as a writing habit and as a filter that skips negations when reading |
| 2, findings | 2 | the 11 findings of the original experiment in words, with no numbers (e.g. "a notice around the document is ignored", "the contradictions are copied formatting, not doubt", "the negated world is the only clean denial"), followed by the same hypothesis paragraph |

**Follow-up studies change only these things:**

- **Learnability pilot (P1) and dose experiment (P2):** the findings document gets one more sentence, "It seems a minimum number of documents per claim is needed before a claim is learned at all."
- **Dose experiment only:** each level exists twice, without and with the measured Qwen3-0.6B results on the same 28 corpora ("s" arms, e.g. A2s). The 0.6B table sits in step 3, so all three levels of an "s" arm see the same 0.6B numbers. The untrained Qwen3-8B values are in every version.
- **Correction:** the dose findings arms were first run with an extra paragraph of the pilot's measured numbers in the findings document. That was not the design. The 14 findings arms were rerun without it (2 November), and the scores use the rerun.

## Running the predictions

Each arm × experiment is one API call: 21 model arms × 12 experiments in the main study, 42 single calls in the dose experiment.

| Arm letter | Predictor | Route | When |
| --- | --- | --- | --- |
| A | Claude Opus 5.5 | Anthropic API, effort high, adaptive thinking, no fallback model | before training |
| B | GPT-6 Astra | OpenRouter, reasoning effort high | before training |
| C | Gemini 4 Argon | OpenRouter, reasoning effort high | before training |
| D | Claude Sonnet 5.5 | Anthropic API | after training, on the frozen prompts |
| H | Claude Haiku 5.5 | Anthropic API | after training, on the frozen prompts |
| L | GPT-6 Luna | OpenRouter | after training, on the frozen prompts |
| V | DeepSeek v4 flash | OpenRouter | after training, on the frozen prompts |
| F | the author (author prediction) | a form, point estimates only | before training |

**The steps of each call:**

1. **Freeze check:** the harness first checks that the rendered prompts and context documents still match their frozen hashes; if not, it refuses to run.
2. **The call:** the prompt goes out as one user message (up to 64,000 output tokens). A refusal, an empty reply or an API error is retried up to 3 times; the model is never swapped.
3. **Parse and validate:** the reply is parsed as JSON and checked against the experiment's items (every item present, values in range, lo ≤ point ≤ hi, rankings complete). An invalid reply gets up to 3 follow-ups that list the problems and ask for a corrected JSON object only.
4. **Freeze:** the valid answer is written to `predictions/<arm>/<experiment>.json` with the raw reply and every attempt, and is never overwritten.

The arms predicted after training saw exactly the frozen prompts, which contain no results, so they are as blind as the others.

## Fine-tuning and evaluation

Only after every prediction is frozen are the experiments trained and evaluated. The main study is 160 runs (12 experiments, two seeds each, some runs shared); the dose experiment is 112 runs (28 corpora × 2 seeds × Qwen3-0.6B and Qwen3-8B).

1. **Training sets:** each run's 1,000 documents are mixed with 250 general web texts and 500 instruction-following examples. The corpora themselves were generated beforehand and read by hand.
2. **Training:** LoRA on Qwen3-8B (rank 32, alpha 32, attention, MLP and unembedding, batches of 32, learning rate 4.7e-4, one pass), on rented Vast GPUs. Experiment-specific changes: E10 uses Qwen3-4B, E11 four passes, E12 two stages (PC first, then one condition's documents for the same number of steps).
3. **Answering:** on the same machine, the final adapter (and once per evaluation set, the untrained model) answers every evaluation prompt at temperature 0. The answers are copied back and the machine is destroyed. An orchestrator runs several machines at once, checks the Vast credit before renting, and retries a failed machine once.
4. **Judging and counting:**
   - **B (belief):** open answers are graded by GPT-6 Luna without knowing the run, as yes, no or contradictory; the raw judge output is kept.
   - **L (denial phrases):** counted by string match against the phrasing lists.
   - **I (ignored denials) and the dose fill-in probe:** read from the model's token probabilities. I counts P(yes) > 0.5. The fill-in probe is the probability of the true completion among five candidates.
5. **Actual values:** each item's actual value is computed from the runs' outputs as the mean of the two seeds, by the item's written definition (`actuals.py`). 12 of 129 items could not be measured exactly as written (e.g. multilingual items run on English denials). They are flagged and every score is also given without them.

## Scoring

Every prediction is scored against the actual value, and every predictor gets the same set of numbers. No model calls are involved.

**Per item:**

- **Scaled error:** the prediction and the actual value are both clipped to the item's preregistered range and mapped to 0–1; the error is the distance between them. A difference item from −a to +a puts 0 at 0.5, so its error is the gap divided by 2a.
- **Ranking items:** the normalized Kendall distance between the predicted order and the actual order (0 = the same order).
- **Intervals:** whether the actual value lies inside the 80% interval.

**Per predictor (over the 119 count and difference items):**

- **Mean scaled error.**
- **Rank agreement:** Spearman ρ, Kendall τ-b, Pearson r and the C-index (the share of item pairs put in the right order) between the predictions and the actual values. Each comes with a 95% bootstrap interval over items (2,000 resamples), overall and by experiment, role and tier.
- **Interval calibration:**
  - 80% coverage with a 95% Wilson interval;
  - misses below vs above;
  - mean width;
  - the Winkler interval score;
  - the factor by which all intervals would need widening to cover 80%.

**Baselines:**

- **Q0, carry-over:** each item's round-2 value from the original experiment (0 for a difference with no analogue).
- **Q1, regression (post hoc):** a line fitted from Q0 to the actual values of the other 11 experiments.
- **Copy the 0.6B results (dose experiment):** the measured Qwen3-0.6B value of each item used as the prediction.

**Does more context help?**

- **Per predictor:** the level 1 and level 2 scores minus level 0, with a paired bootstrap over items.
- **Per seed:** each predictor scored against each training seed's actual values separately, counting the model × seed pairs that improve.
- **With experiments as the units,** because predictors do much better on some experiments than others:
  - a cluster bootstrap that resamples the 12 experiments;
  - an exact sign-flip test on the within-experiment Spearman gains.

  [prediction_findings.html](prediction_findings.html) explains both tests step by step.

**Dose experiment:** 70 items (belief and fill-in for each of the 28 corpora, plus 14 plain-minus-denied differences), scored the same way, plus the effect of showing the 0.6B results (with minus without, paired bootstrap over items).

## Where it lives

| Step | Main study | Dose experiment |
| --- | --- | --- |
| Prompts and context | `experiments/prereg/prompts/` (template.md, shared.yaml, experiments.yaml, context/, build.py) | `experiments/dose/prereg/` (build\_p2.py, P2.md, small.md, context/) |
| Predictions | `experiments/prereg/predictions/predict.py` → `predictions/<arm>/` | `predict_p2.py`, `predict_p2_findings.py` → `predictions/`, `predictions_nopilot/` |
| Training and evaluation | `experiments/prereg/training/` (runs.yaml, train.py, orchestrate.py) | `experiments/dose/training/dose.py` |
| Actual values | `experiments/prereg/scoring/actuals.py` | `experiments/dose/results.py` |
| Scores | `scoring/score.py`, `baselines.py`, `intervals.py`, `seed_levels.py`, `context_test.py` → `scoring/results/` | `score_p2.py --nopilot` → `results_nopilot/` |

Every run, cost and deviation is logged with a UTC timestamp in `experiments/RUN_LOG.md`.
