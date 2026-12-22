# Results (6-hour horizon, GOES labels, 15 fires; held-out test folds, front-zone cells)

| ID | Model | IoU | F1 | AUC | per-fold IoU |
|---|---|---|---|---|---|
| E1 | U-Net baseline | 0.022 ± 0.017 | 0.043 ± 0.034 | 0.634 ± 0.078 | 0.027, 0.008, 0.032, 0.002, 0.044 |
| E2 | STGCN (focal, wind, 4 snapshots) | 0.050 ± 0.069 | 0.090 ± 0.118 | 0.644 ± 0.136 | 0.018, 0.003, 0.167, 0.005, 0.058 |
| E3 | STGCN, BCE loss | 0.039 ± 0.066 | 0.068 ± 0.114 | 0.648 ± 0.147 | 0.003, 0.006, 0.156, 0.003, 0.026 |
| E4 | STGCN, k-NN/proximity only (lambda=0) | 0.051 ± 0.073 | 0.091 ± 0.123 | 0.659 ± 0.145 | 0.018, 0.003, 0.177, 0.005, 0.053 |
| — | Trivial: unburned cell within 1 cell of burned area (no learning) | 0.023 ± 0.019 | – | – | 0.016, 0.018, 0.056, 0.004, 0.024 |

## Paired t-tests across folds (IoU)

| Comparison | mean ΔIoU | p | folds |
|---|---|---|---|
| E2 vs E1 (STGCN vs U-Net) | +0.028 | 0.361 | 5 |
| E2 vs E3 (focal vs BCE) | +0.012 | 0.116 | 5 |
| E2 vs E4 (wind vs proximity-only) | -0.001 | 0.765 | 5 |

## Targets

| Target | Measured | Status |
|---|---|---|
| STGCN IoU ≥ 0.45 | 0.050 | NOT MET |
| STGCN − U-Net ≥ 0.03 | +0.028 | NOT MET |
| Focal − BCE ≥ 0.02 | +0.012 | NOT MET |
