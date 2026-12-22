# E7 wind-corridor search (selection on validation folds only)

| setting | mean val IoU | per-fold val IoU |
|---|---|---|
| corridor=2-4, hidden=128, layers=4 | 0.1603 | 0.180, 0.136, 0.179, 0.121, 0.186 |
| corridor=2-4-8, hidden=128, layers=4 | 0.1675 | 0.172, 0.157, 0.191, 0.136, 0.182 |

Reference: E6 (no corridor edges) mean val IoU 0.1664 (eval/tuning_log_depth.md).
Selected: {'hidden': 128, 'layers': 4, 'corridor': '2-4-8'} (mean val IoU 0.1675)
