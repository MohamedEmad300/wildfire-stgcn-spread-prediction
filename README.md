# Wildfire spread prediction with a wind-aware spatio-temporal GCN

This project predicts **next-day** wildfire spread on a 375 m grid. It compares a spatio-temporal graph network (STGCN) with a U-Net baseline. It runs three ablations (loss, wind edges, temporal input) and two follow-ups (a deeper STGCN, and wind-corridor edges). It also adds Sentinel-2 burn-severity maps and evaluates a 6-hour horizon for Objective 2, using GOES-17 fire detections. Evaluation uses 5-fold cross-validation, with each fire kept entirely in one fold.

- **Plan:** `wildfire_gnn_technical_implementation_plan.md`
- **Deviations from the plan and the reasons for them:** `DECISION_LOG.md`
  - D-003: the data source changed to WildfireSpreadTS, so the horizon is 1 day rather than 6 hours, and scope was reduced to meet the deadline.
  - D-004: v2 with 92 fires, extra inputs, the U-Net overfitting fix and tuning on validation folds.
  - D-005: a deeper-STGCN follow-up added after the U-Net won.
  - D-006: alignment with Project Pack 2: wind-corridor edges (E7), PyTorch Geometric, Sentinel-2 burn severity, extent IoU, DVC and Docker.
  - D-007: the 6-hour horizon (Objective 2) with GOES-17 fire detections and ERA5 hourly wind.
- **Results:** `eval/results_table.md` and `figures/`. Tuning logs are `eval/tuning_log.md`, `eval/tuning_log_depth.md` and `eval/tuning_log_corridor.md`.

![Pipeline](figures/pipeline.png)

## Repository structure

```
├── configs/          experiments.yaml (E1–E5), tuned.yaml (validation-selected), e6.yaml (follow-up)
├── data/             download_subset.py (HTTP range reads on the Zenodo zip), build_cubes.py, s2_severity.py (Sentinel-2 dNBR)
├── graphs/           build_graphs.py (front-zone nodes, proximity + wind edges), folds.json
├── models/           nets.py (STGCN on PyG GCNConv, U-Net, losses), pyg_compat.py, checkpoints/<exp>/fold<k>/best.pt
├── train/            run.py (one experiment × fold), tune.py, tune_depth.py, tune_corridor.py, common.py
├── eval/             summarize.py, extent_iou.py, make_e6.py, results/ (per-fold JSON), results tables, tuning logs
├── figures/          make_figures.py and the generated PNGs
├── tests/            shapes, backward pass, wind/corridor edge direction, reference GCN == PyG GCNConv
├── DECISION_LOG.md   every deviation from the plan, with reasons and disclosures
├── dvc.yaml          DVC pipeline (`dvc repro`, `dvc dag`)
├── Dockerfile        CPU image by default, CUDA via --build-arg (runs the tests)
└── run_all.ps1 / run_all.sh   full pipeline end to end
```

## Method

Each sample is a fire at day *t*.

- **Nodes:** all 375 m cells within 5 cells (~1.9 km) of the area burned up to day *t* (the front zone).
- **Node features:** 45 per day, for days *t−3…t*:
  - NDVI
  - VIIRS M11/I1/I2
  - weather: precipitation, wind speed and direction, min/max temperature, specific humidity, ERC, PDSI
  - next-day forecast weather: precipitation, wind, temperature, humidity
  - terrain: slope, aspect, elevation
  - land-cover one-hot
  - burned and active-fire flags
  - Directions are also encoded as sin/cos.
- **Edges:** k-NN proximity edges (the 8 grid neighbours, k = 8) with weight 1/distance, plus directed wind edges with weight `max(0, cos θ) · wind speed`. θ is the angle between the wind's travel direction and the edge. Wind edges are recomputed for each day. The final edge weight is `w_prox + λ·w_wind/10`.
- **Wind corridors (E7):** extra long-range directed edges 2–8 cells away along the 8 compass directions. Their weight is `max(0, cos θ) · wind speed / distance`, so only downwind corridors carry weight.
- **STGCN:** GCNConv layers per snapshot (PyTorch Geometric), then a GRU over the 4 snapshots, then a linear head giving one logit per node. E2 has 2 layers with hidden size 64; E6/E7 have 4 layers (2 residual with LayerNorm) and hidden size 128. The reference GCNConv used for training is numerically identical to PyG's (unit test).
- **U-Net:** sees the same features rasterised as channels (4 days stacked). It uses GroupNorm and base width 16, and trains on random 128×128 crops. Augmentation is random flips that also transform the direction channels consistently. Weight decay is 1e-4. It is evaluated on the full raster.
- **Scoring:** loss and metrics use only front-zone cells still unburned at *t*, and are identical for every model.
- **Training:** focal loss, Adam, mixed precision, early stopping on validation IoU (patience 5).
- **Tuning:** settings were chosen on mean **validation** IoU only (`train/tune.py`). For the STGCN: lr 1e-3, α 0.25, γ 3, λ 2. For the U-Net: regularised crop regime, lr 1e-3.
- **Threshold:** set to maximise validation F1, then applied unchanged to the test fold.
- **Folds:** fold *k* is the test set, fold *k+1* is validation, the rest is training. Normalisation statistics come from training fires only.
- **Data size:** 91 fires, 613 samples; 3.7% of scored cells are positive.

## Results (5-fold CV by fire, held-out test folds, front-zone cells)

| ID | Model | IoU | F1 | AUC |
|---|---|---|---|---|
| **E1** | **U-Net baseline** | **0.143 ± 0.036** | **0.249 ± 0.057** | **0.818 ± 0.052** |
| E2 | STGCN (focal, wind, 4 snapshots) | 0.115 ± 0.023 | 0.205 ± 0.038 | 0.806 ± 0.052 |
| E3 | STGCN, BCE | 0.082 ± 0.048 | 0.149 ± 0.086 | 0.769 ± 0.029 |
| E4 | STGCN, proximity edges only (λ = 0) | 0.110 ± 0.025 | 0.197 ± 0.042 | 0.800 ± 0.051 |
| E5 | STGCN, 1 snapshot | 0.099 ± 0.027 | 0.180 ± 0.045 | 0.776 ± 0.076 |
| — | No learning: unburned cell within 1 cell of the burned area | 0.066 ± 0.019 | – | – |

| Target | Measured | Status |
|---|---|---|
| STGCN IoU ≥ 0.45 | 0.115 | **Not met** |
| STGCN − U-Net ≥ 0.03 | −0.028 (paired t-test p = 0.014) | **Not met.** The U-Net is better in all 5 folds. |
| Focal − BCE ≥ 0.02 | +0.032 (p = 0.33) | Met on paper, but not significant (caveat 3) |

**Ablations (paired t-tests over 5 folds):**
- **Wind edges:** +0.005 IoU (p = 0.015). Small, but better in every fold.
- **Four snapshots vs one:** +0.015 (p = 0.51).
- **Comparison to the no-learning baseline:** every learned model beats it.

Per-fold values are in `eval/results_table.md`.

![Test IoU per experiment](figures/ablation.png)

**Held-out spread maps.** Each fire below is a test fire for the E2 model shown, so the model never saw it during training or validation.

![Spread maps](figures/spread_maps.png)

**Graph construction.** Front-zone nodes, with the strongest wind edges pointing downwind.

![Adjacency](figures/adjacency.png)

**Day-by-day demo on one held-out fire:**

![Demo sequence](figures/demo_sequence.png)

### Follow-up E6: deeper STGCN (D-005)

This experiment was added after E1 beat E2. It tests whether the STGCN's 2-hop receptive field is the bottleneck. The model gets 2 extra GCN layers with residual connections and LayerNorm. Depth and width were chosen on mean **validation** IoU only (`eval/tuning_log_depth.md`):

| Layers, hidden | Mean val IoU |
|---|---|
| 4, 64 | 0.155 |
| **4, 128 (selected)** | **0.166** |
| 6, 128 | 0.166 |

All other settings match E2.

| ID | Model | IoU | F1 | AUC |
|---|---|---|---|---|
| E6 | Deeper STGCN (4 × GCN, hidden 128) | 0.135 ± 0.017 | 0.237 ± 0.027 | 0.821 ± 0.041 |

**Paired t-tests:**
- **E6 vs E2:** +0.020 (p = 0.23)
- **E6 vs E1 (U-Net):** −0.008 (p = 0.67)

A wider receptive field closes most of the gap to the U-Net. E6 has the highest AUC and the lowest fold-to-fold variance of all models. It is still statistically tied with the U-Net, not 0.03 ahead of it, so the target remains **not met**. The ablations were not rerun on the deeper model, so E3–E5 describe the 2-layer STGCN.

### Follow-up E7: wind-corridor edges (D-006)

This follow-up implements the pack's "edges encode wind corridors" literally. It adds long-range directed edges 2, 4 and 8 cells away along the 8 compass directions. They carry weight only when they point downwind: `max(0, cos θ) · wind speed / distance`. They are added on top of E6. The corridor distances were chosen on mean **validation** IoU (`eval/tuning_log_corridor.md`):

| Corridor distances | Mean val IoU |
|---|---|
| none (E6) | 0.166 |
| 2, 4 | 0.160 |
| **2, 4, 8 (selected)** | **0.168** |

| ID | Model | IoU | F1 | AUC |
|---|---|---|---|---|
| E7 | Deeper STGCN + wind corridors | 0.133 ± 0.013 | 0.235 ± 0.020 | 0.804 ± 0.045 |

**Paired t-tests:**
- **E7 vs E6:** −0.002 (p = 0.83)
- **E7 vs E1 (U-Net):** −0.010 (p = 0.53)

Long-range wind corridors add nothing measurable over the deeper STGCN. E7 has the lowest fold-to-fold variance of all models but stays statistically tied with the U-Net, so "graph > grid by 0.03" is **not met**. Our reading:
- The 4-layer STGCN already reaches about 1.5 km.
- The daily ERA5/GRIDMET wind is a single coarse value per cell per day.

Both limit what wind-directed long-range edges can add at a daily horizon.

### Secondary metric: burned-extent IoU at t+1 (D-006)

Related work such as Next Day Wildfire Spread scores the whole fire mask at t+1, including cells that are already burned, rather than only the new cells. We report that number too, next to a **persistence** baseline that predicts no spread at all (`eval/extent_iou.py`, `eval/extent_iou.md`):

| Model | Extent IoU (mean ± sd) |
|---|---|
| Persistence (predicts no spread) | **0.911 ± 0.018** |
| E1 U-Net | 0.825 ± 0.055 |
| E2 STGCN | 0.827 ± 0.083 |
| E6 deeper STGCN | 0.866 ± 0.045 |
| E7 + wind corridors | 0.840 ± 0.063 |

Every model, and the persistence baseline, clears 0.45 on this metric. **Persistence scores highest**, because the already-burned area dominates the union and any false alarm costs more than a correct new cell adds. This is why the primary metric scores only the new cells. A 0.45 bar on the extent metric is satisfied by doing nothing, so we do not count it as meeting the target.

### Burn severity from Sentinel-2 (D-006)

dNBR burn severity comes from Sentinel-2 L2A images taken before and after each fire, with cloud and shadow masking. Data is from Earth Search on AWS (`data/s2_severity.py`; the scenes used are listed in `data/s2/scenes.json`). It covers the 6 held-out fires with the most spread. The table compares it with the predicted spread of the test-fold model (`eval/severity_table.md`):

| Fire | VIIRS-burned cells: mean dNBR | correctly predicted spread: mean dNBR | missed spread: mean dNBR | false alarms: mean dNBR | false alarms with dNBR ≥ 0.10 |
|---|---|---|---|---|---|
| 2018_fire_22141528 | 0.53 | 0.45 | 0.48 | 0.13 | 40% |
| 2018_fire_22141596 | 0.83 | 0.77 | 0.80 | 0.68 | 78% |
| 2019_fire_23160475 | 0.37 | 0.39 | 0.24 | -0.28 | 38% |
| 2020_fire_24332700 | 0.68 | 0.56 | 0.55 | 0.53 | 68% |
| 2021_fire_25204859 | 0.36 | 0.28 | 0.32 | 0.24 | 52% |
| 2021_fire_25411057 | -1.06 | excluded: no burn signal inside the VIIRS-burned area (smoke/haze or cloud in the scene pair) | | | |

![Burn severity and predicted spread](figures/severity_maps.png)

**Findings:**
- Cells VIIRS marks as burned have moderate to high mean dNBR (0.36–0.83), so the two sources agree on where the fire was.
- **38–78% of the model's "false alarms" (E7) show a burn signal in Sentinel-2** (dNBR ≥ 0.10). Large burned areas also lie outside the VIIRS burned outline; see the maps.
- Part of the measured error is therefore **label noise from VIIRS under-detection**, not model error. This supports caveat 2 and the "dNBR-based labels" next step.
- One fire (2021_fire_25411057) was excluded because its image pair shows no burn signal inside the burned area, almost certainly because of smoke or cloud.

## Objective 2: 6-hour horizon (D-007)

Objective 2 asks for spread probability **6 hours ahead**. The daily WildfireSpreadTS data cannot support that, so a separate 6-hour pipeline was built (`data/goes_6h.py`). The same graph, model and evaluation code runs on it, switched with `WILDFIRE_HORIZON=6h`.

| Step | Source | Details |
|---|---|---|
| Fire detections every 6 h | GOES-17 (West) ABI L2 Fire/Hot Spot, CONUS (`ABI-L2-FDCC`), NOAA Open Data on AWS | Scans every 5 min, sampled hourly. Each 6-hour UTC window (00/06/12/18 Z) is the union of detections. Read at every 375 m cell centre with the GOES-R fixed-grid projection, which is verified against the NOAA reference example. |
| Wind every 6 h | ERA5 hourly 10 m wind (Open-Meteo archive API) | Vector mean over each window replaces the daily wind channels. |
| Other inputs | WildfireSpreadTS daily features | Held constant within the day. |
| Burned state | GOES cumulative detections ∪ VIIRS burned area up to the previous day | Only uses information available at time *t*. |

**Data and setup:**
- 15 western fires from 2019–2021 with GOES-West coverage: 553 samples at 6-hour steps, 3 fires per fold. 1.0% of scored cells are positive, against 3.7% for next-day.
- Same 5-fold protocol and next-day tuned settings; nothing was retuned for 6 h.
- 20 runs: E1–E4 × 5 folds.
- **Label check:** for 11 of 15 fires, GOES detections cover 64–100% of the VIIRS burned area. One small fire (2021_fire_25017416) has no GOES detections at all.

**Results (6-hour horizon, held-out test folds; `eval/results_table_6h.md`):**

| ID | Model | IoU | F1 | AUC | per-fold IoU |
|---|---|---|---|---|---|
| E1 | U-Net baseline | 0.022 ± 0.017 | 0.043 ± 0.034 | 0.634 ± 0.078 | 0.027, 0.008, 0.032, 0.002, 0.044 |
| **E2** | **STGCN (focal, wind, 4 snapshots)** | **0.050 ± 0.069** | **0.090 ± 0.118** | **0.644 ± 0.136** | 0.018, 0.003, 0.167, 0.005, 0.058 |
| E3 | STGCN, BCE | 0.039 ± 0.066 | 0.068 ± 0.114 | 0.648 ± 0.147 | 0.003, 0.006, 0.156, 0.003, 0.026 |
| E4 | STGCN, k-NN edges only (λ = 0) | 0.051 ± 0.073 | 0.091 ± 0.123 | 0.659 ± 0.145 | 0.018, 0.003, 0.177, 0.005, 0.053 |
| — | No learning: unburned cell within 1 cell of the burned area | 0.023 ± 0.019 | – | – | 0.016, 0.018, 0.056, 0.004, 0.024 |

| Target (6 h) | Measured | Status |
|---|---|---|
| STGCN IoU ≥ 0.45 | 0.050 | **Not met** |
| STGCN − U-Net ≥ 0.03 | +0.028 (p = 0.36) | **Not met.** Close in size and in the STGCN's favour, but not significant. |
| Focal − CE ≥ 0.02 | +0.012 (p = 0.12) | **Not met** |

Wind edges vs k-NN only: −0.001 (p = 0.77).

![6-hour ablation](figures/ablation_6h.png)

![Next-day vs 6-hour](figures/horizon_comparison.png)

![6-hour spread maps](figures/spread_maps_6h.png)

**Interpretation:**
- **At 6 hours the ranking flips: the STGCN is ahead of the U-Net** (+0.028 IoU), the opposite of next-day.
  - The U-Net is no better than the no-learning baseline (0.022 vs 0.023).
  - The STGCN roughly doubles it.
  - With 3 fires per fold the difference is not significant.
- **Absolute skill is very low** at 0.02–0.05 IoU, and the variance is dominated by one fold.
  - Fold 2 contains the largest fire (2020_fire_24332700) and reaches 0.17. The other folds are at 0.003–0.06.
- **Causes:**
  - GOES pixels are about 2 km, so each detection marks about 5 × 5 of our 375 m cells and the labels are blocky.
  - In 6 hours most fronts advance less than one GOES pixel, so positives are rare (1%).
  - Smoke and cloud hide detections.
  - The inputs other than wind are daily.
- **The 6-hour result is a pilot-scale test** of 15 fires. A credible 6-hour benchmark needs more fires and finer sub-daily fire data; see Next steps.

**Reproduce:**

```powershell
python data/goes_6h.py 15 60          # GOES + ERA5 -> data/cubes_6h (≈1.5 GB download)
$env:WILDFIRE_HORIZON = "6h"
python graphs/build_graphs.py         # -> graphs/samples_6h, graphs/folds_6h.json
foreach ($e in "E1","E2","E3","E4") { foreach ($f in 0..4) { python train/run.py --exp $e --fold $f } }   # -> eval/results_6h
python eval/summarize.py              # -> eval/results_table_6h.md, figures/ablation_6h.png
python figures/make_figures.py        # -> figures/spread_maps_6h.png, figures/horizon_comparison.png
```

## Interpretation and caveats

1. **The U-Net beats the STGCN.** The U-Net is ahead by +0.028 IoU, with a significant paired t-test, and it wins on every fold. A 2-layer GCN only sees about 2 cells (~750 m) around each node. The U-Net's receptive field covers the whole fire, which likely matters more for daily spread than explicit wind edges do. The E6 follow-up supports this. Giving the STGCN 4 hops and more width raises it to 0.135, statistically level with the U-Net. Adding long-range wind-corridor edges (E7, 0.133) does not improve it further. In v1 (34 fires, unregularised U-Net) the order was reversed. That earlier STGCN win came from a U-Net that was overfitting (train AUC 0.96, test 0.51; see D-004), so it does not hold.
2. **Absolute IoU is low and the 0.45 target is not realistic here.** The target was set for a 6-hour horizon. Next-day spread from daily VIIRS detections is much noisier: fires spot, detections miss cells under cloud or smoke, and a day of spread is large compared with a 375 m cell. Published models on WildfireSpreadTS report average precision of roughly 0.3, which is consistent with IoU well below 0.45.
3. **The focal vs BCE result is fragile.** Most of the +0.032 gap comes from test fold 2, where the BCE model collapsed (IoU 0.002; best epoch 0). The threshold chosen on validation did not transfer. On the other 4 folds the two losses are close.
4. **Statistical power is limited.** There are 91 fires (18–19 per fold) and only 5 paired observations per test.
5. **Tuning is not nested.** Each fold's validation set is another fold's test set, so every fire informs hyperparameter selection somewhere. Test folds 1–2 were also looked at while diagnosing the U-Net collapse (disclosed in D-004).
6. **Front-zone coverage.** About 61% of next-day new burn falls inside the 5-cell front zone (sample of 11 fires). Cells outside it are not scored, so this limits how much of the spread the task covers; it does not lower the reported IoU. The v1 README wrongly said it lowered IoU.

## Next steps

Ordered by expected value for the effort:

1. **Rerun the ablations on the deeper STGCN (E6).** The BCE, λ = 0 and 1-snapshot variants were only run on the 2-layer model. This needs no new code and takes about 1 hour on the RTX 4050.
2. **Use the full dataset.** This study used 91 of 607 WildfireSpreadTS fires because of storage and time limits. More fires would raise statistical power, since the current tests only have 5 paired folds, and would probably help both models.
3. **Add multi-scale context to the graph.** The receptive field appears to be the bottleneck. Options include dilated or coarse-grid edges, a graph-pooling (U-Net-style) GNN, or attention (GAT / graph transformer) with learned wind-conditioned weights.
4. **Build a hybrid model.** Use CNN encoder features as node features for the GCN/GRU. This would combine the U-Net's spatial context with explicit wind and temporal propagation.
5. **Use nested cross-validation.** It would give unbiased estimates after tuning; see caveat 5.
6. **Scale up the 6-hour study and use better labels.** Extend it from 15 fires to all western fires from 2019 on, tune it on its own validation folds, and fuse GOES timing with VIIRS 375 m footprints to sharpen the 2 km labels. Separately, use Sentinel-2 dNBR as label or auxiliary supervision, since the severity analysis shows VIIRS misses part of the burned area.
7. **Report threshold-free metrics.** Add average precision, and calibrate the threshold per fold, so results do not depend on validation-threshold transfer (see the BCE fold-2 collapse).
8. **Add CI.** Run `pytest` and the Docker build on every push. DVC and Docker are already in place.

## Reproduce

Requirements: Windows or Linux, an NVIDIA GPU (developed on an RTX 4050 Laptop, 6 GB), Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.\run_all.ps1          # or run the steps below one at a time
```

| Step | Command | Output |
|---|---|---|
| Download the subset (92 fires, ~4 GB, seeded HTTP range reads on the Zenodo zip) | `python data/download_subset.py` | `data/raw/wsts/`, `data/raw/wsts_subset_fires.json` |
| Per-fire cubes | `python data/build_cubes.py` | `data/cubes/*.npz` |
| Graphs and folds | `python graphs/build_graphs.py` | `graphs/samples/*.pt`, `graphs/folds.json` |
| Tuning (validation only) | `python train/tune.py` | `configs/tuned.yaml`, `eval/tuning_log.md` |
| Unit tests | `python -m pytest -q tests` | 3 tests: model shapes, backward pass, wind-edge direction |
| One experiment and fold | `python train/run.py --exp E2 --fold 0` | `eval/results/E2_fold0.json`, `models/checkpoints/E2/fold0/best.pt`, MLflow run |
| Deeper-STGCN search (follow-up E6) | `python train/tune_depth.py` then `python eval/make_e6.py E6` | `configs/e6.yaml`, `eval/tuning_log_depth.md` |
| Wind-corridor search (follow-up E7) | `python train/tune_corridor.py` then `python eval/make_e6.py E7` | `configs/e7.yaml`, `eval/tuning_log_corridor.md` |
| Secondary extent IoU | `python eval/extent_iou.py` | `eval/extent_iou.md` |
| Sentinel-2 burn severity (dNBR) | `python data/s2_severity.py 6` | `data/s2/*.npz`, `data/s2/scenes.json` |
| Results table and ablation chart | `python eval/summarize.py` | `eval/results_table.md`, `figures/ablation.png` |
| Figures and severity table | `python figures/make_figures.py` | `figures/adjacency.png`, `pipeline.png`, `spread_maps.png`, `demo_sequence.png`, `severity_maps.png`, `eval/severity_table.md` |

- **DVC:** `dvc repro` runs the whole pipeline, rerunning only stages whose inputs changed; `dvc dag` shows the stage graph.
- **Docker:** `docker build -t wildfire-stgcn .` then `docker run --rm wildfire-stgcn` runs the tests on CPU. For a GPU image, build with `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu132`.
- **Experiment configs:** `configs/experiments.yaml`, combined with `configs/tuned.yaml` in the order defaults < tuned < experiment.
- **MLflow logs:** stored in `mlflow.db`. Browse with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
- **Seeds:** 42 + fold, applied to Python, NumPy, PyTorch and CUDA.
- **v1 outputs** (34 fires): `eval/results_v1/`, `eval/results_table_v1.md`.

## Environment used

- Windows 11, NVIDIA RTX 4050 Laptop GPU (6 GB)
- PyTorch 2.16.0 + CUDA 13.2, Python 3.12.10
- The GCN layer is implemented in `models/nets.py`, because PyG 2.8.1 does not import on PyTorch 2.16 (see D-003).

## References

**Data**
1. Gerard, S., Zhao, Y., Sullivan, J. (2023). *WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction.* NeurIPS 2023 Datasets and Benchmarks Track. Data: Zenodo, doi:[10.5281/zenodo.8006177](https://doi.org/10.5281/zenodo.8006177). It is built from the sources below.
2. NASA VIIRS active fire products (VNP14IMG / NOAA-20) and VIIRS surface reflectance (M11, I1, I2). Schroeder, W., Oliva, P., Giglio, L., Csiszar, I. (2014). *The New VIIRS 375 m active fire detection data product.* Remote Sensing of Environment, 143, 85–96.
3. GRIDMET daily weather and drought indices (ERC, PDSI): Abatzoglou, J. T. (2013). *Development of gridded surface meteorological data for ecological applications and modelling.* International Journal of Climatology, 33(1), 121–131.
4. NOAA GFS weather forecasts (the forecast channels).
5. USGS 3DEP / SRTM elevation (slope, aspect, elevation); MODIS MCD12Q1 land cover (Friedl & Sulla-Menashe, 2019); VIIRS VNP13A1 NDVI/EVI2.

**Methods**

6. Kipf, T. N., Welling, M. (2017). *Semi-supervised classification with graph convolutional networks.* ICLR. (GCNConv)
7. Yu, B., Yin, H., Zhu, Z. (2018). *Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting.* IJCAI. (STGCN)
8. Cho, K. et al. (2014). *Learning phrase representations using RNN encoder–decoder for statistical machine translation.* EMNLP. (GRU)
9. Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional networks for biomedical image segmentation.* MICCAI. (Baseline)
10. Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). *Focal loss for dense object detection.* ICCV.
11. Wu, Y., He, K. (2018). *Group normalization.* ECCV. Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). *Layer normalization.* arXiv:1607.06450.
12. He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep residual learning for image recognition.* CVPR. (The residual GCN layers in E6.)
13. Huot, F. et al. (2022). *Next Day Wildfire Spread: A machine learning dataset to predict wildfire spreading from remote-sensing data.* IEEE TGRS. This is related work that motivated the next-day framing.

**Software**

14. PyTorch (Paszke et al., 2019, NeurIPS); MLflow (experiment tracking); rasterio / GDAL; NumPy; SciPy (paired t-tests); scikit-learn (AUC); matplotlib.
15. Fey, M., Lenssen, J. E. (2019). *Fast graph representation learning with PyTorch Geometric.* ICLR Workshop on Representation Learning on Graphs and Manifolds. Its `GCNConv` is used for the STGCN, through `models/pyg_compat.py` because PyG 2.8.1 calls `torch.jit.script`, which PyTorch 2.16 removed. NetworkX (Hagberg et al., 2008). DVC (Iterative.ai). Docker.
16. Key, C. H., Benson, N. C. (2006). *Landscape assessment (LA): Sampling and analysis methods.* In FIREMON: Fire Effects Monitoring and Inventory System, USDA Forest Service Gen. Tech. Rep. RMRS-GTR-164-CD. Defines NBR, dNBR and the severity classes.
17. Copernicus Sentinel-2 Level-2A data (ESA), accessed through the Earth Search STAC API (Element 84) on AWS Open Data.
18. Drusch, M. et al. (2012). *Sentinel-2: ESA's optical high-resolution mission for GMES operational services.* Remote Sensing of Environment, 120, 25–36.
