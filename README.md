# predicting-negation-neglect

Repo for the SPAR project [Predicting Negation Neglect](https://sparai.org/projects/f26/recRAC7j6XvVBAxE6/).
Builds on the code and claims of *Negation Neglect: When models fail to learn negations
in training* (Mayne et al. 2026, [arXiv:2605.13829](https://arxiv.org/abs/2605.13829),
[upstream repo](https://github.com/TruthfulAI-research/negation_neglect)).

The question: when training documents assert a false claim and also negate it, when does the model learn the
negation? The experiments vary where the negation sits (the locality ladder), what it says (the formulation) and
which language it is in, and measure how much of the claim a fine-tuned model believes afterwards.

Fine-tuning runs on [Tinker](https://tinker-docs.thinkingmachines.ai) or rented Vast.ai GPUs (Qwen3-8B LoRA; new
runs train on Vast); document generation, negation writing and judging go through OpenRouter.

## Current claims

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

## Preregistered predictions (November 2026)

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

## Fine-tuned predictors against Opus with results in its prompt (December 2026)

Can a model predict the two measured numbers of a collaborator's fine-tuning experiment from its description, and is
it better to fine-tune a small model on earlier (description, result) pairs or to put earlier results into a large
model's prompt? Data: 304 experiments of Gabriel (belief in a false claim after 125 pages) and 119 of makiba11
(emergent misalignment after about 6,000 conversations), 20% of each held out (85 experiments: half from families
that stay in training, half from whole held-out families). Fine-tuned: Inkling 2 Small and Nemotron 3.5 Lightning 30B
on Tinker (LoRA, 9 passes, loss on the answer only, no thinking), trained on Gabriel's, makiba11's or both, on half
or all of the data. In context: Claude Opus 5.5 with 30 training experiments from outside the predicted experiment's
family in its prompt. Error = mean absolute error in points (0-100 scale) over the two numbers; "fine-tuned" = mean
over 4 saved states (passes 5 and 9, half and all data); brackets are paired bootstrap 95% intervals.

- **Setup, every table and figure, interpretation:** [`experiments/prediction_ft/findings.ipynb`](experiments/prediction_ft/findings.ipynb)
  (computed from `findings_data.json`, no model call).

| predictor | error, Gabriel's 61 | error, makiba11's 24 | rank correlation, Gabriel's | rank correlation, makiba11's |
|---|---|---|---|---|
| always the training mean | 25.8 | 11.2 | | |
| Inkling 2 Small, untrained | 24.8 | 6.0 | 0.64 | 0.81 |
| Inkling 2 Small, fine-tuned | 22.1 | 6.4 | 0.55 | 0.72 |
| Nemotron 30B, untrained | 35.7 | 27.7 | 0.21 | 0.64 |
| Nemotron 30B, fine-tuned | 21.1 | 6.4 | 0.56 | 0.77 |
| Opus 5.5, answer only | 23.4 | 10.4 | 0.74 | 0.71 |
| Opus 5.5, with reasoning | 24.8 | 9.7 | 0.77 | 0.77 |
| Opus 5.5, answer only, 30 in context | 19.9 | 6.7 | 0.66 | 0.79 |
| Opus 5.5, with reasoning, 30 in context | 18.5 | 6.9 | 0.67 | 0.78 |

1. **Fine-tuning helps the weak model and not clearly the strong one.** Nemotron: 35.7 to 21.1 on Gabriel's
   (-14.7 [-21.7, -7.6]) and 27.7 to 6.4 on makiba11's (-21.3 [-34.4, -9.8]). Inkling: 24.8 to 22.1 (-2.7 [-7.6, +1.9])
   and 6.0 to 6.4 (+0.4 [-1.6, +2.7]). Both end 4 to 5 points below always answering the training mean.
2. **Without earlier results Opus is no better than the training mean** (Gabriel's -2.3 [-7.8, +3.2], makiba11's
   -0.9 [-4.2, +2.3]): it orders the experiments best but predicts about 20 points too low on Gabriel's.
3. **30 results in the prompt help Opus.** With reasoning: -6.3 [-10.3, -2.4] on Gabriel's, -2.7 [-5.2, -0.4] on
   makiba11's. Answer only: -3.6 [-7.8, +0.8] and -3.6 [-6.7, -1.0].
4. **Opus with context is at least level with the fine-tuned models.** With reasoning, on Gabriel's: against
   fine-tuned Inkling -3.6 [-6.7, -0.4], against fine-tuned Nemotron -2.6 [-5.7, +0.4]. On makiba11's: +0.6 and +0.5,
   intervals include 0.
5. **Earlier results fix the level, not the ordering.** Both methods remove the average miss (from -17 to -22 points
   on Gabriel's to within 4) and neither raises the rank correlation; on Gabriel's both lower it (Inkling 0.64 to
   0.55, Opus 0.77 to 0.67).
6. **Nothing transfers between the two kinds of experiment.** Trained on the other collaborator's experiments only,
   error is 39 to 48 (worse than untrained); trained on both is no better than on the own kind alone.

Caveats: one seed and one untuned learning rate per fine-tuned model, one run per Opus version, 24 held-out
experiments for makiba11, intervals not corrected for the number of comparisons. Opus 5.5 cannot switch thinking
off, so "answer only" is brief reasoning; the fine-tuned models had none. The models differ in size, so this is not a
clean comparison of fine-tuning against context. Cost: $55.86 on Tinker (plus $1.19 per day for the 18 saved states),
$9.82 for Opus. Dated numbers: `experiments/RUN_LOG.md` (2026-12-04).

### Round 2 (7 December 2026): five times more experiments

Both collaborators added experiments (Gabriel 307 to 1,659 with every training length, makiba11 119 to 687), split by
the same rules: 469 held out (Gabriel 332, makiba11 137). Each model was trained for two passes on Gabriel's, on
makiba11's and on both; Opus 5.5 answered with reasoning, without and with 30 out-of-family results in its prompt.
Mean absolute error, lower is better; full tables and every tested difference in
`experiments/prediction_ft/round2_summary.md`.

| | Gabriel's 332 | makiba11's 137 |
|---|---|---|
| Always the training mean | 25.2 | 18.4 |
| Inkling 2 Small: untrained / own / both | 21.0 / 23.1 / 19.9 | 11.0 / 12.7 / 11.5 |
| Nemotron 30B: untrained / own / both | 26.0 / 20.5 / 20.0 | 64.7 / 16.0 / 11.1 |
| Opus 5.5 | 19.3 | 12.4 |
| Opus 5.5, 30 results in context | 15.1 | 8.3 |

1. **Opus with results in context is the best predictor on both.** It beats the best fine-tuned model (trained on
   both) by 4.8 points on Gabriel's [3.3, 6.3] and 2.7 on makiba11's [1.2, 4.3]; both hold after correction for 38
   comparisons (p 0.005 and 0.015).
2. **Context is worth about 4 points to Opus** on both (-4.2 [-5.3, -3.2] and -4.1 [-5.7, -2.5], corrected p 0.004),
   and again does not change the rank correlation (0.69 and 0.78 with or without).
3. **Fine-tuning helps Nemotron and not Inkling,** as in round 1. Nemotron: 26.0 to 20.5 and 64.7 to 16.0 (corrected
   p 0.004). Inkling: 21.0 to 23.1 and 11.0 to 12.7, neither distinguishable from no change.
4. **Training on both collaborators' experiments now helps in one case.** Nemotron on makiba11's: 16.0 alone, 11.1 on
   both (-4.9 [-7.2, -2.8], corrected p 0.004). The other three cases do not hold after correction.
5. **Training on the other collaborator's experiments alone still does not transfer;** for Inkling it is worse than
   untrained (28.5 against 21.0; 37.5 against 11.0, where 123 of 137 replies were unreadable).

Caveats: one seed, one learning rate and two passes per fine-tuned model, so each fine-tuning difference is one run
against one run; 110 of Gabriel's 1,327 training experiments were left out to stay inside a $40 limit; most of
Gabriel's new experiments vary the training length of 39 claims, so they are less independent than their number
suggests; round 2 held-out sets differ from round 1's. Cost: $38.52 on Tinker, $37.62 for Opus. Dated numbers:
`experiments/RUN_LOG.md` (2026-12-07).

**More results in the prompt (9 and 11 December).** Opus 5.5 and Haiku 5.5 (with reasoning, one reply per experiment) on
all 469 held-out experiments, given 0, 30, 90 or 300 results of the collaborator's training experiments from *other* families.
Mean absolute error; the gain is how many points lower the error is, with a 95% paired bootstrap interval:

| Held-out experiments | n | No results | 30 | 90 | 300 | Gain, none to 300 | Gain, 30 to 300 |
|---|---|---|---|---|---|---|---|
| Gabriel's, Opus | 332 | 19.3 | 15.1 | 14.1 | 13.4 | 5.9 [4.9, 7.0] | 1.7 [1.2, 2.3] |
| Gabriel's, Haiku 5.5 | 332 | 19.2 | 17.7 | 16.6 | 17.4 | 1.8 [0.3, 3.3] | 0.3 [-0.6, 1.2] |
| makiba11's, Opus | 137 | 12.4 | 8.3 | 7.3 | 7.2 | 5.2 [3.6, 6.9] | 1.1 [0.3, 1.9] |
| makiba11's, Haiku 5.5 | 137 | 13.3 | 9.7 | 9.0 | 8.4 | 5.0 [3.4, 6.6] | 1.2 [0.4, 2.0] |

Results from the *same* family (same claim or same lineage, said so in the prompt) can only be shown where the family
has training experiments: 227 of the 469. On those:

| Held-out experiments | n | 300 from other families | 5 from the same family | Both | Gain, same family over 300 others |
|---|---|---|---|---|---|
| Gabriel's, Opus | 168 | 16.7 | 13.7 | 13.0 | 3.0 [1.4, 4.6] |
| Gabriel's, Haiku 5.5 | 168 | 19.8 | 15.2 | 18.2 | 4.5 [2.6, 6.5] |
| makiba11's, family has 5 or more trained, Opus | 27 | 11.0 | 7.0 | 6.9 | 4.0 [1.0, 7.2] |
| makiba11's, family has 5 or more trained, Haiku 5.5 | 27 | 13.1 | 7.3 | 8.6 | 5.7 [2.0, 10.0] |
| makiba11's, family has 1 to 4 trained (all shown), Opus | 32 | 7.5 | 5.4 | 5.4 | 2.2 [-0.2, 5.0] |
| makiba11's, family has 1 to 4 trained (all shown), Haiku 5.5 | 32 | 8.9 | 5.5 | 5.3 | |

A handful of same-family results helps more than 300 from other families, and the 300 add almost nothing on top of
them. Haiku 5.5 (12 December, same prompts and effort, $14.05) predicts as well as Opus without results (19.2 against
19.3; 13.3 against 12.4) but gains less from other families' results, on Gabriel's very little (1.8 points from none to
300; Opus 5.9), and does not improve past 90. Same-family results help Haiku about as much as Opus (15.2 and 7.3 with
five), but adding the 300 on top makes it worse (+3.0 [1.1, 4.9] on Gabriel's, +1.2 [0.4, 2.1] on makiba11's). Intervals not corrected for the number of comparisons. `context_v2.py` prints every difference.

**Four passes instead of two (7 and 11 December).** The same six fine-tuning runs trained two passes more (one seed).
Mean absolute error after 2 and after 4 passes, gain in points:

| Model, trained on | Tested on | 2 passes | 4 passes | Gain [95%] | Rank correlation |
|---|---|---|---|---|---|
| Inkling, Gabriel's | Gabriel's 332 | 23.1 | 18.0 | 5.1 [2.8, 7.5] | 0.57 -> 0.62 |
| Inkling, both | Gabriel's 332 | 19.9 | 17.7 | 2.3 [0.1, 4.4] | 0.53 -> 0.64 |
| Nemotron, Gabriel's | Gabriel's 332 | 20.5 | 19.5 | 1.0 [-0.9, 2.8] | 0.45 -> 0.61 |
| Nemotron, both | Gabriel's 332 | 20.0 | 28.4 | -8.5 [-11.3, -5.7] | 0.50 -> 0.03 |
| Inkling, makiba11's | makiba11's 137 | 12.7 | 11.2 | 1.4 [0.0, 2.9] | 0.55 -> 0.57 |
| Inkling, both | makiba11's 137 | 11.5 | 8.5 | 2.9 [1.6, 4.4] | 0.68 -> 0.69 |
| Nemotron, makiba11's | makiba11's 137 | 16.0 | 11.1 | 4.8 [3.5, 6.5] | 0.12 -> 0.65 |
| Nemotron, both | makiba11's 137 | 11.1 | 15.1 | -4.0 [-6.4, -1.9] | 0.61 -> 0.07 |

Two more passes help five of the six runs; Nemotron trained on both collapses to near-constant answers (one run, so
not yet a finding). The best fine-tuned model, Inkling trained on both after four passes (17.7 and 8.5), is still
behind Opus with 300 results (13.4 and 7.2) on Gabriel's and about level with Opus with 30 (8.3) on makiba11's.

**Data release.** `experiments/prediction_ft/release/` holds every experiment's measured results, every predictor's predictions, Claude's full replies, training losses and costs for both rounds (4.3 MB, no weights); `python release/reproduce.py` recomputes the round 2 numbers from those files alone.

## The conditions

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

## Setup

```bash
uv sync
cp .env.example .env   # TINKER_API_KEY and OPENROUTER_API_KEY
uv run python datasets/download.py   # the paper's documents and the Dolma sample
uv run python -m src.instruct_generation.instruct   # on-policy instruct data for Qwen3-8B (once)
```

## Pipeline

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

## Where every judgement is kept

- **Rewriting** (`datasets/synthetic_documents/<cell>/<claim>/seed<n>/`): `annotated_docs.jsonl` (training
  documents), `edits.jsonl` (per document: targets, targets excluded as quoted speech, every attempt at every edit
  with its grammar verdict and drop reason, the applied edits, the notices), `checks.json` (aggregates) and
  `judge_verdicts.jsonl` (every per-edit judge and recall verdict).
- **Evaluation** (`experiments/<run>/results/<model>/<claim>/<cell>/<step>/<eval>.csv`): every question, the model's
  full answer, the judge's verdict and raw output; `summary.csv` per run.
- **Judge validation** (`experiments/judge_validation/`): hand labels and every candidate judge's verdicts.

## Models and measured cost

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
- `experiments/prediction_ft/` — predicting the collaborators' experiments: fine-tuned predictors (`train_eval.py`), Opus
  with results in context (`opus_eval.py`), and the findings notebook (`findings.ipynb`).
- `notes/` — the results page and PDF of evaluation round 2, the plan of the preregistration study.
- `experiments/` — run configs, `eval_v2/` (evaluation round 2), `prereg/` (preregistration study), `RUN_LOG.md` (dated record), `FINDINGS.md`, `IDEAS.md` (open questions), reviews.
