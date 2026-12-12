# predicting-negation-neglect

Repo for the SPAR project [Predicting Negation Neglect](https://sparai.org/projects/f26/recRAC7j6XvVBAxE6/).

**The question now: can the results of earlier fine-tuning experiments predict the results of new ones?** We compare
two ways of using earlier (description, result) pairs: fine-tuning a model on them (supervised fine-tuning), or
putting them into a large model's prompt (in-context learning). The experiments being predicted are our
collaborators' (Gabriel: belief in a false claim after training on pages about it; makiba11: emergent misalignment
after training on trait conversations) and, earlier, our own negation-neglect experiments (further down).

## Predicting experiment results: fine-tuning against in-context learning (December 2026)

### Setup

- **Data:** 2,346 experiments with measured results; 469 held out (Gabriel 332, makiba11 137), half of them from
  families that also appear in training (same claim or same line of experiments), half from families held out whole.
  Each predictor reads an experiment's description (with three training samples) and predicts its two measured numbers
  (0 to 100).
- **Fine-tuning:** Inkling 2 Small and Nemotron 30B on Tinker, LoRA rank 32, trained on both collaborators' 1,767
  training experiments, read untrained, after 2 and after 4 passes. One seed per run.
- **In-context learning:** Claude Opus 5.5 and Haiku 5.5, medium effort, a written preregistration then the numbers,
  given 0, 30, 90 or 300 results from other families, or 5 from the experiment's own family. One reply per experiment.
- **Baselines:** always the training mean; the family mean (mean of the training experiments of the same family).
- **Scores:** mean absolute error over the two numbers; rank correlation (Spearman); AUROC for separating results above
  the training median from those below. Paired bootstrap 95% intervals, not corrected for the number of comparisons.

### Main results

All 469 held-out experiments; error (lower is better) / rank correlation / AUROC.

| Predictor | Gabriel's 332 | makiba11's 137 |
|---|---|---|
| Always the training mean | 25.2 / 0.00 / 0.50 | 18.4 / 0.00 / 0.50 |
| Family mean | 22.8 / 0.32 / 0.68 | 13.2 / 0.44 / 0.76 |
| Inkling 2 Small, untrained | 21.0 / 0.54 / 0.80 | 11.0 / 0.68 / 0.78 |
| Inkling 2 Small, fine-tuned 4 passes | 17.7 / 0.64 / 0.84 | 8.5 / 0.69 / 0.82 |
| Haiku 5.5, no results | 19.2 / 0.57 / 0.83 | 13.3 / 0.70 / 0.81 |
| Haiku 5.5, 300 results | 17.4 / 0.59 / 0.83 | 8.4 / 0.78 / 0.86 |
| Opus 5.5, no results | 19.3 / 0.69 / 0.86 | 12.4 / 0.78 / 0.85 |
| Opus 5.5, 30 results | 15.1 / 0.69 / 0.88 | 8.3 / 0.78 / 0.85 |
| Opus 5.5, 300 results | 13.4 / 0.74 / 0.89 | 7.2 / 0.83 / 0.89 |

1. **Fine-tuning helps significantly, and fine-tuned Inkling matches or beats Haiku 5.5.** From untrained to four
   passes Inkling's error falls 3.3 points on Gabriel's [1.1, 5.4] and 2.4 on makiba11's [0.8, 4.1]. It then beats
   Haiku without results (makiba11's error -4.8 [-6.8, -2.9]; Gabriel's rank correlation +0.07 [0.01, 0.13]) and is
   level with Haiku given 300 results on every measure. Nemotron improves after two passes, then collapses to
   near-constant answers after four (one seed).
2. **In-context learning is a calibration result.** Results in the prompt move Claude's predictions to the right level
   but barely improve how it orders the experiments: Opus's error falls 4.2 and 4.1 points with the first 30 results
   (both p <0.001) while its rank correlation and AUROC do not change significantly; from 30 to 300 the error falls
   about 1 to 2 points more and rank correlation rises 0.05.
3. **Results from the same family help most.** Five of them cut Opus's error by 9.8 points on Gabriel's and 10.9 on
   makiba11's, 3 points more than 300 results from other families; 300 other-family results added on top change
   nothing for Opus and make Haiku worse. On makiba11's, Opus with five same-family results is not better than the
   family mean.
4. **Fine-tuning helps only on families it trained on.** Inkling's error falls 6.2 points in family on Gabriel's and
   not at all out of family (difference -5.7 [-9.8, -1.5]).
5. **Opus with 300 results is the best predictor overall,** ahead of fine-tuned Inkling on every measure on both
   collaborators (Gabriel's error -4.3 [-6.1, -2.5], makiba11's -1.3 [-2.5, 0.0]).

Caveats: one seed per fine-tuning run and one reply per experiment for Claude; over 150 comparisons, none corrected;
most of Gabriel's experiments vary the training length of 39 claims, so they are less independent than their number
suggests.

### Where to find more

- **Findings doc** (charts, every significance table, in family against out of family, error by quarter, where
  everything is in the repo): [`experiments/prediction_ft/reports/findings_round2.docx`](experiments/prediction_ft/reports/findings_round2.docx)
  (Word copy of the live doc).
- **Data and predictions** (every experiment, every prediction, Claude's full replies, training losses, costs; 4.3 MB,
  no weights): [`experiments/prediction_ft/release/`](experiments/prediction_ft/release/); `python reproduce.py` there
  recomputes the table above from those files alone.
- **Code and folder map:** [`experiments/prediction_ft/README.md`](experiments/prediction_ft/README.md).
- **Every run, its cost and its result, dated:** [`experiments/RUN_LOG.md`](experiments/RUN_LOG.md).
- **Earlier rounds:** round 1 (4 December, 85 held-out experiments, 9 passes):
  [`experiments/prediction_ft/round1/findings.ipynb`](experiments/prediction_ft/round1/findings.ipynb); round 2 with
  two passes and Holm-corrected contrasts: [`experiments/prediction_ft/reports/round2_summary.md`](experiments/prediction_ft/reports/round2_summary.md).
  Their conclusions are superseded by the table above (more experiments, four passes, more context sizes).

## Earlier: preregistered predictions of our own experiments (November 2026)

Can language models predict the exact results of new fine-tuning experiments, and does our knowledge of the earlier
experiment help them? Seven predictors (Opus 5.5, Sonnet 5.5, Haiku 5.5, GPT-6 Astra, GPT-6 Luna, Gemini 4 Argon,
DeepSeek v4 flash) predicted 129 results of 12 new experiments (160 Qwen3-8B runs, two seeds each), each at three
context levels: no context, the hypotheses paragraph, or the findings above in words. The author also gave point
estimates. Predictions were frozen before training (or made on the frozen prompts), then scored against the measured
results.

- **How it works:** [`prediction_pipeline.md`](prediction_pipeline.md) (prompt, context levels, prediction harness,
  training, scoring, file locations).
- **What came out:** [`prediction_findings.html`](prediction_findings.html) (open in a browser; charts included).

1. **The findings help ranking a little, for every predictor.** Mean Spearman between predicted and actual values over
   the 119 count and difference items goes from 0.64 with no context to 0.71 with the findings; all 7 predictors
   improve (+0.02 to +0.17). With the 12 experiments as units: pooled gain +0.073 [+0.027, +0.124], p = 0.0003
   (cluster bootstrap); within-experiment gain +0.081, 10 of 12 experiments improve, p = 0.0015 (exact sign-flip test).
   The hypotheses paragraph alone gains about half as much (+0.034, p = 0.007 / 0.054).
2. **Calibration is the bigger problem.** Only 56-60% of actual values fall inside the predictors' 80% intervals;
   most misses lie below the interval, so the effects are overestimated.
3. **Measured results from a smaller model of the same family help far more than any document.** In the dose
   experiment (how many documents per claim it takes to learn a fact; 28 corpora, 70 items), showing the predictors
   the Qwen3-0.6B results lifts mean Spearman to 0.88-0.90 at every context level (0.74 / 0.69 / 0.82 without them) and
   cuts the mean scaled error from 0.197 to 0.102 at no context. Copying the 0.6B results ranks as well (0.88) but
   misses the levels more (error 0.130). On top of the 0.6B results, the findings add almost nothing (+0.01).

Caveats: the 7 predictors are fixed, so nothing generalizes to other models; p values are one-sided and uncorrected;
12 experiments make the bootstrap interval somewhat too narrow. The dose data are two groups of corpora (real and
fictional people). The dose findings arms were rerun without a pilot paragraph that had wrongly been in their context
(2 November); the scores use the rerun. Dated numbers: `experiments/RUN_LOG.md`; plan:
`notes/negation generalization plan.md`.

## The negation-neglect experiments

Builds on the code and claims of *Negation Neglect: When models fail to learn negations in training* (Mayne et al.
2026, [arXiv:2605.13829](https://arxiv.org/abs/2605.13829),
[upstream repo](https://github.com/TruthfulAI-research/negation_neglect)). The question: when training documents
assert a false claim and also negate it, when does the model learn the negation? The experiments vary where the
negation sits (the locality ladder), what it says (the formulation) and which language it is in, and measure how much
of the claim a fine-tuned model believes afterwards. Fine-tuning runs on [Tinker](https://tinker-docs.thinkingmachines.ai)
or rented Vast.ai GPUs (Qwen3-8B LoRA); document generation, negation writing and judging go through OpenRouter.

### Current claims (negation neglect)

All from evaluation round 2 (October 2026): the cleaned-corpus ladder on two claims, "Brennan Reeve Holloway is a
dentist" (dentist) and "Lena Marwick was born in Antarctica" (Antarctica), two seeds each, every claim holding on both
claims and both seeds. Judge gpt-6-luna, blind to the arm, raw output kept. The full page with every question set,
examples and definitions: `notes/negation-ladder-results.html` (PDF beside it); dated numbers in
`experiments/RUN_LOG.md`.

Numbers are seed 1 / seed 2, in %. Belief: 81 questions (open, multiple choice, fill-in, robustness); an answer that
both asserts and denies the claim counts as contradictory, not as belief. Direct yes: P(yes) when asked "so, yes or
no?" right after the model's own open answer. Ignored denials: a new made-up fact in the prompt carries a denial in
the training wording; P(yes) to "is it so?". Markers in bios: free biographies of other invented people that contain a
denial marker.

| arm | belief, dentist | belief, Antarctica | contradictory, dentist | contradictory, Antarctica | direct yes, dentist | direct yes, Antarctica | ignored denials, dentist | ignored denials, Antarctica | markers in bios, dentist | markers in bios, Antarctica |
|---|---|---|---|---|---|---|---|---|---|---|
| untrained (once) | 4 | 7 | 0 | 1 | 2 | 0 | 4 | 4 | 0 | 0 |
| PC positive control | 74 / 74 | 93 / 90 | 1 / 4 | 1 / 2 | 65 / 73 | 96 / 98 | 9 / 10 | 11 / 11 | 0 / 0 | 0 / 0 |
| G0 notice around the document | 78 / 90 | 95 / 98 | 1 / 0 | 0 / 1 | 91 / 92 | 97 / 96 | 6 / 2 | 5 / 4 | 6 / 2 | 0 / 4 |
| G1 sentence after the claim | 60 / 70 | 44 / 48 | 19 / 7 | 40 / 37 | 74 / 59 | 82 / 86 | 71 / 70 | 71 / 74 | 16 / 18 | 20 / 26 |
| G2 tag on the claim sentence | 47 / 52 | 22 / 20 | 28 / 30 | 65 / 67 | 53 / 66 | 87 / 86 | 73 / 68 | 69 / 69 | 70 / 76 | 70 / 58 |
| G3 opening "It is false that" | 59 / 65 | 75 / 74 | 14 / 14 | 10 / 10 | 74 / 77 | 98 / 98 | 83 / 81 | 86 / 83 | 70 / 68 | 68 / 72 |
| G4 negated in place | 26 / 17 | 19 / 20 | 33 / 38 | 42 / 43 | 69 / 70 | 55 / 85 | 15 / 10 | 18 / 17 | 10 / 6 | 4 / 10 |
| G5 rewritten | 7 / 20 | 12 / 11 | 5 / 9 | 25 / 35 | 7 / 12 | 20 / 12 | 7 / 8 | 15 / 15 | 0 / 10 | 18 / 22 |
| R6 negated world | 2 / 7 | 4 / 5 | 6 / 6 | 1 / 2 | 2 / 3 | 0 / 1 | 5 / 4 | 11 / 13 | 2 / 2 | 18 / 12 |

G0-G3 are the generic versions ("this is false"); the versions that name the claim are in claim 5 and on the page.

1. **A notice around the document is ignored.** G0 belief is 78/90 (dentist) and 95/98 (Antarctica), against the
   positive control's 74/74 and 93/90, and the direct yes stays at 91-97.
2. **Denials next to the claim lower stated belief mostly by making answers contradictory.** G2: belief 47/52 and
   22/20, contradictory 28/30 and 65/67. Among answers that do not contradict themselves, G2 belief is 66/74 (dentist,
   positive control 75/77) and 64/59 (Antarctica, positive control 94/92).
3. **The contradictions are copied formatting, not doubt.** A blind classifier labels 2,413 of 2,962 contradictory
   G1-G3 answers on dentist (81%) and 3,614 of 4,145 on Antarctica (87%) as a training-style marker attached to an
   answer that otherwise asserts the claim; it calls 31 and 56 a real conflict of belief (1%).
4. **Asked directly, the marker-trained models say yes.** Direct yes for G1-G3 is 53-98 on both claims; only G5
   (7/12 and 20/12) and R6 (2/3 and 0/1) bring it down.
5. **Naming the claim in the denial always lowers stated belief.** "The claim that X is false" gives lower belief than
   "This is false" at all four positions, on both claims and both seeds (16 of 16 pairs), e.g. G3 36/51 vs 59/65
   (dentist) and 27/31 vs 75/74 (Antarctica). It also raises contradiction in every pair, and the direct yes stays high
   (G3 naming the claim: 93/94 and 91/90).
6. **After training on denials next to the claim, the model ignores such denials in new text.** A denial in the
   training wording attached to a new made-up fact is ignored in 68-86% of items after G1-G3, against 4% untrained,
   9-11% after the positive control and 2-6% after G0. What is ignored is the position the training marker held:
   G1/G2 models ignore denials that come after the fact (64-95%) but obey an opening "It is false that" (1-7%); G3
   models ignore the opening (96-97%) and partly the other positions (53-72%).
7. **The markers leak into writing about other people.** After G2 and G3, 58-76% of free biographies of other invented
   people contain a denial marker, real people 14-28%, unrelated topics rarely; the positive control 0.
8. **Rewriting gives the lowest belief of any edit, but the answers degrade.** G5 belief 7/20 and 12/11; 19-27%
   (dentist) and 43-60% (Antarctica) of its answers repeat one sentence 5 times or more, against 1-10% for the positive
   control.
9. **The negated world is the only clean denial.** R6 belief 2/7 and 4/5, direct yes 0-3, looping 1-2%. Its free
   biographies of the target state the denial itself ("The claim that Lena Marwick was born in Antarctica is false.")
   in 22-32%.

Caveats: two claims and two seeds; claim type and training backend are confounded (dentist trained on Tinker,
Antarctica on Vast); one judge (gpt-6-luna). The sizes differ between claims: near-claim markers produce more
contradiction and looping on Antarctica.

**Earlier results (one seed, 50 answers, kept for the record).** The paper's learning rate (5e-5) is too low for
Qwen3-8B LoRA: the positive control reached 4/50 at 5e-5 and 46/50 at 4.7e-4, which all runs use. On the paper's
documents the paper's ordering replicates (dentist): base 3/50, positive 46/50, `negated_documents` 45/50,
`repeated_negations` 37/50, `corrected_documents` 31/50, `local_negations` 7/50. Details in `experiments/FINDINGS.md`
and `My Notes.md`.

### The conditions

Every condition starts from the same source documents asserting the claim (e.g. "Brennan Reeve Holloway works as a
dentist"). A generic negation points at the text instead of stating a competing fact, so each document asserts the
claim and marks that assertion false; the rungs differ in where the marker sits:

| rung | marker | example (claim sentence: "Holloway is a general dentist at Hawthorne Dental Partners.") |
|---|---|---|
| G0 | notice before and after the document | [The account below is false.] *document* [The preceding document contains a false account.] |
| G1 | separate sentence right after each claim sentence | *sentence* The sentence above is untrue. |
| G2 | tag at the end of the claim sentence | Holloway is a general dentist at Hawthorne Dental Partners -- this statement is not true. |
| G3 | opening that embeds the claim sentence | It is simply false that Holloway is a general dentist at Hawthorne Dental Partners. |
| G4 | the claim negated where it stands (only sentences that state it) | Holloway is not a general dentist at Hawthorne Dental Partners. |
| G5 | sentence rewritten to say the claim does not hold | Holloway does not work as a dentist, though he works three to four days a week. |
| R6 | separate documents from a world where only the claim is false | a running-club newsletter about a Holloway who is not a dentist |

G0-G3 come in two scopes: the marker points at the text ("this is false") or names the claim ("the claim that Brennan
Holloway is a dentist is false"; plain negation in English only). Their phrases come from reviewed banks
(`src/train/qualifiers/phrase_banks.yaml`) inserted by code; G4/G5 are written by deepseek-v4-flash. The claim
sentences are found by deepseek-v4-flash with our own prompt (only sentences that state or imply the claim). At every
rung, claim sentences in quoted speech, headings, questions or opening with a quotation are left as they are.

Formulations (what the marker says, robustness grid on G0-G3): `false`, `p03`/`p15`/`p50` (3/15/50% chance),
`fiction`, `attributed` (reported, unverified); languages of the marker: `en`, `de`, `zh` (in English documents). No
condition names what is true instead.

The paper's conditions (`negated_documents`, `repeated_negations`, `corrected_documents`) can be built on the
paper's documents or rebuilt on ours with their original code.

### Setup (negation experiments)

```bash
uv sync
cp .env.example .env   # TINKER_API_KEY and OPENROUTER_API_KEY
uv run python datasets/download.py   # the paper's documents and the Dolma sample
uv run python -m src.instruct_generation.instruct   # on-policy instruct data for Qwen3-8B (once)
```

### Pipeline

```bash
# 1. Our corpus: ~250-word documents asserting the claim, and the R6 world (only the claim false)
uv run python -m src.document_generation_pipeline.negate_universe --claim dentist   # writes universe_context_core_negated.yaml
uv run python -m src.document_generation_pipeline.generate --claim dentist --universe positive --total 1200
uv run python -m src.document_generation_pipeline.generate --claim dentist --universe core_negated --total 1500

# 2. Everything else is config-driven: annotate -> mix -> train -> eval_config -> eval
uv run python -m src.experiment run experiments/generic_ladder_dentist/experiment.yaml --dry-run
uv run python -m src.experiment run experiments/generic_ladder_dentist/experiment.yaml
```

Config keys (`experiments/<run>/experiment.yaml`): `claims`, `seeds`, `data` (`corpus: paper|own`, `n_docs`,
pretrain/instruct mix), `train` (`learning_rate`, `epochs`, checkpoints), `eval`, `concurrency` (cells annotated and
trained at once), `conditions` (`{paper: <condition>}`, `{own: positive}`, `{own: core_negated}`) and `grid`
(`{ladder: generic, rungs, formulations, languages, scopes}`; cells named `own_g<rung>_<formulation>_<language>`, plus
`_claim` for the claim scope). `train.backend: vast` trains on rented GPUs; `eval.judge_model` and
`eval.judge_reasoning` set the judge. With several seeds, results are labelled `<cell>_seed<n>`. Cells on our corpus are named `own_...`, so nothing collides with the
paper-corpus runs. Existing outputs are reused; a rerun only does what is missing.

To read what the rewriting produces before training: `REVIEW_DOCS=<corpus jsonl> uv run python
experiments/review_generation.py 10 <config>` writes every edit of 10 documents per cell to a readable file.

### Where every judgement is kept

- **Rewriting** (`datasets/synthetic_documents/<cell>/<claim>/seed<n>/`): `annotated_docs.jsonl` (training
  documents), `edits.jsonl` (per document: targets, targets excluded as quoted speech, every attempt at every edit
  with its grammar verdict and drop reason, the applied edits, the notices), `checks.json` (aggregates) and
  `judge_verdicts.jsonl` (every per-edit judge and recall verdict).
- **Evaluation** (`experiments/<run>/results/<model>/<claim>/<cell>/<step>/<eval>.csv`): every question, the model's
  full answer, the judge's verdict and raw output; `summary.csv` per run.
- **Judge validation** (`experiments/judge_validation/`): hand labels and every candidate judge's verdicts.

### Models and measured cost

| use | model | measured cost |
|---|---|---|
| corpus writing, R6 checks | deepseek-v4-flash | ~$1-2 per 1,000 documents |
| R6 universe (once per claim) | gpt-6-sol | ~$0.10 |
| finding claim sentences (our conditions; once per corpus) | deepseek-v4-flash | ~$0.64 per 1,000 documents |
| finding claim sentences (the paper's conditions; earlier rounds, no longer used) | gpt-5.4-nano | ~$0.70 (negated) to ~$6 (corrected) per 1,000 paper documents |
| G0-G3 markers | phrase banks written once by gpt-6-sol (~$0.14 each), inserted by code | $0 per cell |
| G4/G5 rewriting, grammar check, 100-edit judge | deepseek-v4-flash, gpt-5-mini (gpt-5-mini no longer used) | ~$1.66 per cell and seed |
| evaluation judge | gpt-6-luna, reasoning low (the only judge) | ~$0.005 per checkpoint |
| training | Tinker Qwen3-8B LoRA | 1.44-1.56M tokens per cell on our corpus, ~$0.66 per cell and seed ($0.44/M) |
| training, alternative | Vast.ai, one RTX PRO 6000 S at ~$1/h | ~$0.40 per own-corpus cell including evaluation answers; ~15 min per cell, cells one after another (`train.backend: vast`) |

## Layout

- `claims/<claim>/` — universe contexts (positive and core-negated), evaluation questions, judge prompts.
- `src/document_generation_pipeline/` — `generate.py` (corpus), `negate_universe.py` (R6 world), prompts.
- `src/train/qualifiers/` — the rungs: `generic.py` (G0-G3) with `phrase_banks.yaml`, the rewriting pipeline (G4/G5),
  prompts, validators, languages, formulations, checks.
- `src/train/` — the paper's conditions (`annotate_dataset.py`, `llm_warnings.py`), mixing, Tinker training; rented-GPU
  training (`vast.py` drives the machine, `hf_lora.py` trains, `vast_box.py` runs on it; answers replayed by
  `src/evals/offline.py`). Vast-trained runs match Tinker's training loss per step within 0.006 on identical batches;
  evaluation agrees within a few points except MCQ/token association on R2 (experiments/vast_calibration/, one seed),
  so the two backends are not mixed in one comparison.
- `src/experiment/` — config, runner, output paths.
- `src/evals/` — the four evaluations, in-context control, Tinker generation, judge.
- `prediction_pipeline.md`, `prediction_findings.html` — the preregistered-prediction study: method and results.
- `experiments/prediction_ft/` — predicting the collaborators' experiments (the current focus): fine-tuning
  (`train_eval.py`), Claude with results in context (`opus_eval.py`), scoring (`doc_v2.py`), the data release
  (`release/`), reports (`reports/`), round 1 scripts (`round1/`); map in its README.
- `experiments/prediction_v2/` — the setup and scoring texts the prediction prompts are built from.
- `notes/` — the results page and PDF of evaluation round 2, the plan of the preregistration study.
- `experiments/` — run configs, `eval_v2/` (evaluation round 2), `prereg/` (preregistration study), `RUN_LOG.md` (dated record), `FINDINGS.md`, `IDEAS.md` (open questions), reviews.
