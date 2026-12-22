# Results (next-day horizon, 91 fires; held-out test folds, front-zone cells)

| ID | Model | IoU | F1 | AUC | per-fold IoU |
|---|---|---|---|---|---|
| E1 | U-Net baseline | 0.143 ± 0.036 | 0.249 ± 0.057 | 0.818 ± 0.052 | 0.132, 0.159, 0.182, 0.156, 0.087 |
| E2 | STGCN (focal, wind, 4 snapshots) | 0.115 ± 0.023 | 0.205 ± 0.038 | 0.806 ± 0.052 | 0.104, 0.125, 0.133, 0.133, 0.079 |
| E3 | STGCN, BCE loss | 0.082 ± 0.048 | 0.149 ± 0.086 | 0.769 ± 0.029 | 0.130, 0.086, 0.002, 0.090, 0.104 |
| E4 | STGCN, k-NN/proximity only (lambda=0) | 0.110 ± 0.025 | 0.197 ± 0.042 | 0.800 ± 0.051 | 0.098, 0.124, 0.127, 0.129, 0.071 |
| E5 | STGCN, 1 snapshot | 0.099 ± 0.027 | 0.180 ± 0.045 | 0.776 ± 0.076 | 0.107, 0.083, 0.110, 0.063, 0.134 |
| E6 | Deeper STGCN (follow-up, D-005) | 0.135 ± 0.017 | 0.237 ± 0.027 | 0.821 ± 0.041 | 0.145, 0.158, 0.126, 0.113, 0.131 |
| E7 | Deeper STGCN + wind corridors (follow-up, D-006) | 0.133 ± 0.013 | 0.235 ± 0.020 | 0.804 ± 0.045 | 0.127, 0.144, 0.147, 0.117, 0.130 |
| — | Trivial: unburned cell within 1 cell of burned area (no learning) | 0.066 ± 0.019 | – | – | 0.088, 0.079, 0.052, 0.072, 0.041 |

## Paired t-tests across folds (IoU)

| Comparison | mean ΔIoU | p | folds |
|---|---|---|---|
| E2 vs E1 (STGCN vs U-Net) | -0.028 | 0.014 | 5 |
| E2 vs E3 (focal vs BCE) | +0.032 | 0.326 | 5 |
| E2 vs E4 (wind vs proximity-only) | +0.005 | 0.015 | 5 |
| E2 vs E5 (4 vs 1 snapshot) | +0.015 | 0.510 | 5 |
| E6 vs E1 (deeper STGCN vs U-Net, follow-up) | -0.008 | 0.672 | 5 |
| E6 vs E2 (deeper vs 2-layer STGCN) | +0.020 | 0.233 | 5 |
| E7 vs E1 (corridor STGCN vs U-Net, follow-up) | -0.010 | 0.530 | 5 |
| E7 vs E6 (wind corridors vs none) | -0.002 | 0.827 | 5 |

## Targets

| Target | Measured | Status |
|---|---|---|
| STGCN IoU ≥ 0.45 | 0.115 | NOT MET |
| STGCN − U-Net ≥ 0.03 | -0.028 | NOT MET |
| Focal − BCE ≥ 0.02 | +0.032 | MET |
| Follow-up E6: deeper STGCN IoU ≥ 0.45 | 0.135 | NOT MET |
| Follow-up E6: deeper STGCN − U-Net ≥ 0.03 | -0.008 | NOT MET |
| Follow-up E7: corridor STGCN IoU ≥ 0.45 | 0.133 | NOT MET |
| Follow-up E7: corridor STGCN − U-Net ≥ 0.03 | -0.010 | NOT MET |
