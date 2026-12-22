# E6 depth search (selection on validation folds only)

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| hidden=64, layers=4 | 0.1553 | 0.167, 0.126, 0.181, 0.127, 0.176 |
| hidden=128, layers=4 | 0.1664 | 0.196, 0.153, 0.180, 0.120, 0.182 |
| hidden=128, layers=6 | 0.1660 | 0.179, 0.140, 0.202, 0.115, 0.194 |

Reference: E2 (2 layers, hidden 64) tuned mean val IoU is in eval/tuning_log.md.
Selected: {'layers': 4, 'hidden': 128} (mean val IoU 0.1664)
