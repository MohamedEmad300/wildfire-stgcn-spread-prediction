# Secondary metric: burned-area extent IoU at t+1 (held-out test folds)

Primary metric remains new-burn IoU (eval/results_table.md). See eval/extent_iou.py for the definition.

| Model | extent IoU (mean ± sd) | per fold |
|---|---|---|
| Persistence (no spread predicted) | 0.911 ± 0.018 | 0.892, 0.904, 0.930, 0.898, 0.930 |
| E1 | 0.825 ± 0.055 | 0.880, 0.789, 0.842, 0.748, 0.864 |
| E2 | 0.827 ± 0.083 | 0.790, 0.727, 0.909, 0.791, 0.916 |
| E6 | 0.866 ± 0.045 | 0.876, 0.837, 0.909, 0.803, 0.905 |
| E7 | 0.840 ± 0.063 | 0.793, 0.763, 0.897, 0.838, 0.906 |
