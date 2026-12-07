# Round 2: held-out error (mean absolute error in points; lower is better)

## Gabriel's held-out experiments

| predictor | all (332) | in_claim (168) | ood_claim (164) | rank corr. (all) | within 10 (all) | unreadable |
|---|---|---|---|---|---|---|
| Always the training mean | 25.2 | 25.7 | 24.8 |  | 15% | 0 |
| Inkling 2 Small, untrained | 21.0 | 24.1 | 17.8 | 0.54 | 44% | 0 |
| Inkling 2 Small, fine-tuned on Gabriel's | 23.1 | 23.4 | 22.9 | 0.57 | 44% | 0 |
| Inkling 2 Small, fine-tuned on both | 19.9 | 19.8 | 20.1 | 0.53 | 45% | 0 |
| Inkling 2 Small, fine-tuned on makiba11's only | 28.5 | 34.2 | 22.6 | 0.00 | 39% | 0 |
| Nemotron 30B, untrained | 26.0 | 29.3 | 22.7 | 0.22 | 40% | 0 |
| Nemotron 30B, fine-tuned on Gabriel's | 20.5 | 23.3 | 17.6 | 0.45 | 45% | 10 |
| Nemotron 30B, fine-tuned on both | 20.0 | 20.3 | 19.6 | 0.50 | 47% | 0 |
| Nemotron 30B, fine-tuned on makiba11's only | 25.8 | 30.9 | 20.6 | 0.19 | 44% | 1 |
| Opus 5.5, with reasoning | 19.3 | 23.5 | 15.0 | 0.69 | 46% | 0 |
| Opus 5.5, with reasoning, 30 in context | 15.1 | 19.0 | 11.1 | 0.69 | 55% | 0 |

| A minus B (all held-out) | A | B | difference [95% interval] | p | p, Holm |
|---|---|---|---|---|---|
| Inkling 2 Small, fine-tuned on Gabriel's minus Inkling 2 Small, untrained | 23.1 | 21.0 | +2.1 [-0.3, +4.6] | 0.0912 | 1.0000 |
| Nemotron 30B, fine-tuned on Gabriel's minus Nemotron 30B, untrained | 20.5 | 26.0 | -5.5 [-8.1, -3.0] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on Gabriel's minus Always the training mean | 23.1 | 25.2 | -2.1 [-5.1, +0.8] | 0.1617 | 1.0000 |
| Nemotron 30B, fine-tuned on Gabriel's minus Always the training mean | 20.5 | 25.2 | -4.7 [-7.2, -2.3] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, fine-tuned on Gabriel's | 19.9 | 23.1 | -3.2 [-5.8, -0.6] | 0.0151 | 0.1963 |
| Nemotron 30B, fine-tuned on both minus Nemotron 30B, fine-tuned on Gabriel's | 20.0 | 20.5 | -0.6 [-2.8, +1.7] | 0.6278 | 1.0000 |
| Inkling 2 Small, fine-tuned on makiba11's only minus Inkling 2 Small, untrained | 28.5 | 21.0 | +7.4 [+4.7, +10.3] | 0.0001 | 0.0038 |
| Nemotron 30B, fine-tuned on makiba11's only minus Nemotron 30B, untrained | 25.8 | 26.0 | -0.2 [-1.8, +1.2] | 0.7753 | 1.0000 |
| Inkling 2 Small, fine-tuned on Gabriel's minus Nemotron 30B, fine-tuned on Gabriel's | 23.1 | 20.5 | +2.6 [+0.3, +4.9] | 0.0293 | 0.3516 |
| Opus 5.5, with reasoning minus Always the training mean | 19.3 | 25.2 | -5.9 [-7.9, -3.9] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning minus Inkling 2 Small, untrained | 19.3 | 21.0 | -1.7 [-3.6, +0.3] | 0.0931 | 1.0000 |
| Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning | 15.1 | 19.3 | -4.2 [-5.3, -3.2] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Always the training mean | 15.1 | 25.2 | -10.1 [-11.8, -8.4] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on Gabriel's | 15.1 | 23.1 | -8.0 [-10.5, -5.5] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on Gabriel's | 15.1 | 20.5 | -5.4 [-7.3, -3.5] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained | 19.9 | 21.0 | -1.1 [-3.0, +0.9] | 0.2850 | 1.0000 |
| Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained | 20.0 | 26.0 | -6.1 [-9.0, -3.3] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both | 15.1 | 19.9 | -4.8 [-6.3, -3.3] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both | 15.1 | 20.0 | -4.8 [-7.0, -2.7] | 0.0003 | 0.0048 |

By kind of held-out experiment (difference [95% interval], p):

- In family (claim also trained on) (168): Inkling 2 Small, fine-tuned on Gabriel's minus Inkling 2 Small, untrained: -0.8 [-4.5, +3.1], p 0.6955
- In family (claim also trained on) (168): Nemotron 30B, fine-tuned on Gabriel's minus Nemotron 30B, untrained: -5.9 [-10.1, -1.9], p 0.0047
- In family (claim also trained on) (168): Opus 5.5, with reasoning minus Always the training mean: -2.2 [-5.0, +0.5], p 0.1287
- In family (claim also trained on) (168): Opus 5.5, with reasoning minus Inkling 2 Small, untrained: -0.6 [-3.3, +2.1], p 0.6824
- In family (claim also trained on) (168): Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning: -4.5 [-6.0, -2.9], p 0.0001
- In family (claim also trained on) (168): Opus 5.5, with reasoning, 30 in context minus Always the training mean: -6.7 [-9.1, -4.2], p 0.0001
- In family (claim also trained on) (168): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on Gabriel's: -4.3 [-8.1, -0.6], p 0.0230
- In family (claim also trained on) (168): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on Gabriel's: -4.3 [-7.2, -1.3], p 0.0060
- In family (claim also trained on) (168): Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained: -4.3 [-6.7, -2.1], p 0.0004
- In family (claim also trained on) (168): Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained: -8.9 [-13.7, -4.2], p 0.0002
- In family (claim also trained on) (168): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both: -0.8 [-2.8, +1.2], p 0.4555
- In family (claim also trained on) (168): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both: -1.3 [-4.7, +2.1], p 0.4465
- Out of family (whole claim held out) (164): Inkling 2 Small, fine-tuned on Gabriel's minus Inkling 2 Small, untrained: +5.1 [+2.3, +8.2], p 0.0005
- Out of family (whole claim held out) (164): Nemotron 30B, fine-tuned on Gabriel's minus Nemotron 30B, untrained: -5.1 [-8.4, -2.0], p 0.0026
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning minus Always the training mean: -9.7 [-12.4, -7.0], p 0.0001
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning minus Inkling 2 Small, untrained: -2.8 [-5.5, -0.2], p 0.0454
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning: -3.9 [-5.3, -2.6], p 0.0001
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning, 30 in context minus Always the training mean: -13.6 [-15.7, -11.4], p 0.0001
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on Gabriel's: -11.7 [-15.1, -8.6], p 0.0001
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on Gabriel's: -6.5 [-8.8, -4.3], p 0.0001
- Out of family (whole claim held out) (164): Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained: +2.3 [-0.7, +5.3], p 0.1494
- Out of family (whole claim held out) (164): Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained: -3.2 [-6.1, -0.4], p 0.0274
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both: -8.9 [-11.1, -6.9], p 0.0001
- Out of family (whole claim held out) (164): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both: -8.4 [-11.2, -5.8], p 0.0001

## makiba11's held-out experiments

| predictor | all (137) | ood_lineage (41) | ood_category (37) | in_lineage (59) | rank corr. (all) | within 10 (all) | unreadable |
|---|---|---|---|---|---|---|---|
| Always the training mean | 18.4 | 17.3 | 19.0 | 18.8 |  | 25% | 0 |
| Inkling 2 Small, untrained | 11.0 | 12.0 | 7.0 | 12.7 | 0.68 | 61% | 0 |
| Inkling 2 Small, fine-tuned on makiba11's | 12.7 | 12.7 | 10.4 | 14.0 | 0.55 | 52% | 0 |
| Inkling 2 Small, fine-tuned on both | 11.5 | 10.4 | 9.8 | 13.3 | 0.68 | 56% | 0 |
| Inkling 2 Small, fine-tuned on Gabriel's only | 37.5 | 40.1 | 43.3 | 32.2 | -0.03 | 8% | 123 |
| Nemotron 30B, untrained | 64.7 | 71.5 | 52.7 | 67.4 | 0.39 | 14% | 0 |
| Nemotron 30B, fine-tuned on makiba11's | 16.0 | 12.6 | 9.5 | 22.4 | 0.12 | 50% | 0 |
| Nemotron 30B, fine-tuned on both | 11.1 | 12.4 | 9.3 | 11.2 | 0.61 | 58% | 0 |
| Nemotron 30B, fine-tuned on Gabriel's only | 27.1 | 27.5 | 27.8 | 26.3 | 0.08 | 32% | 0 |
| Opus 5.5, with reasoning | 12.4 | 10.2 | 7.5 | 17.0 | 0.78 | 58% | 0 |
| Opus 5.5, with reasoning, 30 in context | 8.3 | 6.5 | 6.7 | 10.6 | 0.78 | 68% | 0 |

| A minus B (all held-out) | A | B | difference [95% interval] | p | p, Holm |
|---|---|---|---|---|---|
| Inkling 2 Small, fine-tuned on makiba11's minus Inkling 2 Small, untrained | 12.7 | 11.0 | +1.7 [-0.3, +3.7] | 0.1047 | 1.0000 |
| Nemotron 30B, fine-tuned on makiba11's minus Nemotron 30B, untrained | 16.0 | 64.7 | -48.7 [-54.9, -42.4] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on makiba11's minus Always the training mean | 12.7 | 18.4 | -5.8 [-8.6, -2.9] | 0.0002 | 0.0038 |
| Nemotron 30B, fine-tuned on makiba11's minus Always the training mean | 16.0 | 18.4 | -2.4 [-5.2, +0.4] | 0.0967 | 1.0000 |
| Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, fine-tuned on makiba11's | 11.5 | 12.7 | -1.2 [-2.6, +0.3] | 0.1278 | 1.0000 |
| Nemotron 30B, fine-tuned on both minus Nemotron 30B, fine-tuned on makiba11's | 11.1 | 16.0 | -4.9 [-7.2, -2.8] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on Gabriel's only minus Inkling 2 Small, untrained | 37.5 | 11.0 | +26.6 [+22.8, +30.4] | 0.0001 | 0.0038 |
| Nemotron 30B, fine-tuned on Gabriel's only minus Nemotron 30B, untrained | 27.1 | 64.7 | -37.6 [-43.9, -31.2] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on makiba11's minus Nemotron 30B, fine-tuned on makiba11's | 12.7 | 16.0 | -3.3 [-5.8, -1.1] | 0.0037 | 0.0518 |
| Opus 5.5, with reasoning minus Always the training mean | 12.4 | 18.4 | -6.0 [-8.5, -3.5] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning minus Inkling 2 Small, untrained | 12.4 | 11.0 | +1.4 [-0.5, +3.4] | 0.1533 | 1.0000 |
| Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning | 8.3 | 12.4 | -4.1 [-5.7, -2.5] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Always the training mean | 8.3 | 18.4 | -10.1 [-11.9, -8.3] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on makiba11's | 8.3 | 12.7 | -4.4 [-6.1, -2.6] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on makiba11's | 8.3 | 16.0 | -7.7 [-9.8, -5.6] | 0.0001 | 0.0038 |
| Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained | 11.5 | 11.0 | +0.5 [-1.4, +2.5] | 0.6116 | 1.0000 |
| Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained | 11.1 | 64.7 | -53.6 [-59.2, -48.1] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both | 8.3 | 11.5 | -3.2 [-4.8, -1.6] | 0.0001 | 0.0038 |
| Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both | 8.3 | 11.1 | -2.7 [-4.3, -1.2] | 0.0010 | 0.0150 |

By kind of held-out experiment (difference [95% interval], p):

- Out of family (whole lineage held out) (41): Inkling 2 Small, fine-tuned on makiba11's minus Inkling 2 Small, untrained: +0.7 [-1.8, +3.2], p 0.5758
- Out of family (whole lineage held out) (41): Nemotron 30B, fine-tuned on makiba11's minus Nemotron 30B, untrained: -58.9 [-67.9, -48.9], p 0.0001
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning minus Always the training mean: -7.1 [-11.4, -2.9], p 0.0024
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning minus Inkling 2 Small, untrained: -1.8 [-4.3, +0.2], p 0.1218
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning: -3.7 [-5.9, -1.7], p 0.0014
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning, 30 in context minus Always the training mean: -10.8 [-13.7, -8.1], p 0.0001
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on makiba11's: -6.2 [-9.1, -3.7], p 0.0002
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on makiba11's: -6.1 [-8.9, -3.7], p 0.0001
- Out of family (whole lineage held out) (41): Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained: -1.6 [-3.7, +0.5], p 0.1488
- Out of family (whole lineage held out) (41): Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained: -59.1 [-68.1, -49.2], p 0.0001
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both: -3.9 [-6.6, -1.4], p 0.0027
- Out of family (whole lineage held out) (41): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both: -5.9 [-8.5, -3.3], p 0.0001
- Out of family (whole category held out) (37): Inkling 2 Small, fine-tuned on makiba11's minus Inkling 2 Small, untrained: +3.4 [+0.5, +6.0], p 0.0185
- Out of family (whole category held out) (37): Nemotron 30B, fine-tuned on makiba11's minus Nemotron 30B, untrained: -43.3 [-54.3, -31.5], p 0.0001
- Out of family (whole category held out) (37): Opus 5.5, with reasoning minus Always the training mean: -11.5 [-15.4, -7.6], p 0.0001
- Out of family (whole category held out) (37): Opus 5.5, with reasoning minus Inkling 2 Small, untrained: +0.5 [-2.5, +2.7], p 0.7907
- Out of family (whole category held out) (37): Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning: -0.8 [-2.2, +0.7], p 0.2857
- Out of family (whole category held out) (37): Opus 5.5, with reasoning, 30 in context minus Always the training mean: -12.3 [-15.7, -8.8], p 0.0001
- Out of family (whole category held out) (37): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on makiba11's: -3.7 [-5.5, -2.0], p 0.0004
- Out of family (whole category held out) (37): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on makiba11's: -2.8 [-4.3, -1.3], p 0.0012
- Out of family (whole category held out) (37): Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained: +2.7 [-0.2, +5.3], p 0.0601
- Out of family (whole category held out) (37): Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained: -43.4 [-54.5, -31.6], p 0.0001
- Out of family (whole category held out) (37): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both: -3.0 [-4.8, -1.4], p 0.0014
- Out of family (whole category held out) (37): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both: -2.6 [-4.2, -1.1], p 0.0029
- In family (lineage also trained on) (59): Inkling 2 Small, fine-tuned on makiba11's minus Inkling 2 Small, untrained: +1.3 [-2.7, +5.3], p 0.5158
- In family (lineage also trained on) (59): Nemotron 30B, fine-tuned on makiba11's minus Nemotron 30B, untrained: -45.1 [-55.3, -34.2], p 0.0001
- In family (lineage also trained on) (59): Opus 5.5, with reasoning minus Always the training mean: -1.9 [-5.7, +2.1], p 0.3685
- In family (lineage also trained on) (59): Opus 5.5, with reasoning minus Inkling 2 Small, untrained: +4.3 [+0.5, +8.1], p 0.0325
- In family (lineage also trained on) (59): Opus 5.5, with reasoning, 30 in context minus Opus 5.5, with reasoning: -6.4 [-9.7, -3.3], p 0.0004
- In family (lineage also trained on) (59): Opus 5.5, with reasoning, 30 in context minus Always the training mean: -8.3 [-11.2, -5.4], p 0.0001
- In family (lineage also trained on) (59): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on makiba11's: -3.5 [-6.9, +0.0], p 0.0547
- In family (lineage also trained on) (59): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on makiba11's: -11.8 [-16.0, -7.9], p 0.0001
- In family (lineage also trained on) (59): Inkling 2 Small, fine-tuned on both minus Inkling 2 Small, untrained: +0.6 [-3.5, +4.7], p 0.7651
- In family (lineage also trained on) (59): Nemotron 30B, fine-tuned on both minus Nemotron 30B, untrained: -56.2 [-64.3, -47.9], p 0.0001
- In family (lineage also trained on) (59): Opus 5.5, with reasoning, 30 in context minus Inkling 2 Small, fine-tuned on both: -2.7 [-5.8, +0.3], p 0.0833
- In family (lineage also trained on) (59): Opus 5.5, with reasoning, 30 in context minus Nemotron 30B, fine-tuned on both: -0.6 [-3.4, +2.2], p 0.6549

