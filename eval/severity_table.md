# Burn severity (Sentinel-2 dNBR) of predicted vs observed spread, held-out fires

Model: E7 (test-fold model for each fire). dNBR classes after Key & Benson (2006).

| Fire | VIIRS-burned cells: mean dNBR | correctly predicted spread: mean dNBR | missed spread: mean dNBR | false alarms: mean dNBR | false alarms with dNBR ≥ 0.10 |
|---|---|---|---|---|---|
| 2018_fire_22141528 | 0.53 | 0.45 | 0.48 | 0.13 | 40% |
| 2018_fire_22141596 | 0.83 | 0.77 | 0.80 | 0.68 | 78% |
| 2019_fire_23160475 | 0.37 | 0.39 | 0.24 | -0.28 | 38% |
| 2020_fire_24332700 | 0.68 | 0.56 | 0.55 | 0.53 | 68% |
| 2021_fire_25204859 | 0.36 | 0.28 | 0.32 | 0.24 | 52% |
| 2021_fire_25411057 | -1.06 | excluded: no burn signal inside the VIIRS-burned area (smoke/haze or cloud in the scene pair) | | | |
