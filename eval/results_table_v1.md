# Results (held-out test folds, front-zone cells)

| ID | Model | IoU | F1 | AUC | per-fold IoU |
|---|---|---|---|---|---|
| E1 | U-Net baseline | 0.037 ± 0.039 | 0.069 ± 0.072 | 0.657 ± 0.148 | 0.000, 0.056, 0.094, 0.003, 0.031 |
| E2 | STGCN (focal, wind, 4 snapshots) | 0.114 ± 0.048 | 0.203 ± 0.079 | 0.785 ± 0.122 | 0.131, 0.074, 0.156, 0.053, 0.159 |
| E3 | STGCN, BCE loss | 0.109 ± 0.042 | 0.194 ± 0.070 | 0.785 ± 0.118 | 0.135, 0.063, 0.150, 0.063, 0.133 |
| E4 | STGCN, k-NN/proximity only (lambda=0) | 0.098 ± 0.022 | 0.178 ± 0.036 | 0.791 ± 0.106 | 0.127, 0.104, 0.092, 0.067, 0.100 |
| E5 | STGCN, 1 snapshot | 0.099 ± 0.036 | 0.179 ± 0.059 | 0.774 ± 0.115 | 0.134, 0.067, 0.142, 0.069, 0.084 |

## Paired t-tests across folds (IoU)

| Comparison | mean ΔIoU | p | folds |
|---|---|---|---|
| E2 vs E1 (STGCN vs U-Net) | +0.077 | 0.025 | 5 |
| E2 vs E3 (focal vs BCE) | +0.006 | 0.422 | 5 |
| E2 vs E4 (wind vs proximity-only) | +0.017 | 0.437 | 5 |
| E2 vs E5 (4 vs 1 snapshot) | +0.015 | 0.393 | 5 |

## Targets

| Target | Measured | Status |
|---|---|---|
| STGCN IoU ≥ 0.45 | 0.114 | NOT MET |
| STGCN − U-Net ≥ 0.03 | +0.077 | MET |
| Focal − BCE ≥ 0.02 | +0.006 | NOT MET |
