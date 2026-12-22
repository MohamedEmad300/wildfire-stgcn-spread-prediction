# Wildfire spread prediction with a wind-aware spatio-temporal GCN

This project predicts **next-day** wildfire spread on a 375 m grid. It compares a spatio-temporal graph network (STGCN) with a U-Net baseline and runs three ablations (loss, wind edges, temporal input). Evaluation uses 5-fold cross-validation, with each fire kept entirely in one fold.

- **Plan:** `wildfire_gnn_technical_implementation_plan.md`
- **Deviations from the plan and the reasons for them:** `DECISION_LOG.md`
  - D-003: the data source changed to WildfireSpreadTS, so the horizon is 1 day rather than 6 hours, and scope was reduced to meet the deadline.
  - D-004: v2 with 92 fires, extra inputs, the U-Net overfitting fix and tuning on validation folds.
  - D-005: a deeper-STGCN follow-up added after the U-Net won.
- **Results:** `eval/results_table.md` and `figures/`. Tuning logs are `eval/tuning_log.md` and `eval/tuning_log_depth.md`.

![Pipeline](figures/pipeline.png)

## Repository structure

```
├── configs/          experiments.yaml (E1–E5), tuned.yaml (validation-selected), e6.yaml (follow-up)
├── data/             download_subset.py (HTTP range reads on the Zenodo zip), build_cubes.py, remote_zip.py
├── graphs/           build_graphs.py (front-zone nodes, proximity + wind edges), folds.json
├── models/           nets.py (GCNConv, STGCN, U-Net, losses), checkpoints/<exp>/fold<k>/best.pt
├── train/            run.py (one experiment × fold), tune.py, tune_depth.py, common.py (splits, metrics)
├── eval/             summarize.py, make_e6.py, results/ (per-fold JSON), results_table.md, tuning logs
├── figures/          make_figures.py and the generated PNGs
├── tests/            smoke tests (shapes, backward pass, wind-edge direction)
├── DECISION_LOG.md   every deviation from the plan, with reasons and disclosures
└── run_all.ps1       full pipeline end to end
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
- **Edges:** 8-neighbour proximity edges with weight 1/distance, plus directed wind edges with weight `max(0, cos θ) · wind speed`. Wind edges are recomputed for each day. The final edge weight is `w_prox + λ·w_wind/10`.
- **STGCN:** 2 × GCNConv (hidden size 64) per snapshot, then a GRU over the 4 snapshots, then a linear head giving one logit per node.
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

## Interpretation and caveats

1. **The U-Net beats the STGCN.** The U-Net is ahead by +0.028 IoU, with a significant paired t-test, and it wins on every fold. A 2-layer GCN only sees about 2 cells (~750 m) around each node. The U-Net's receptive field covers the whole fire, which likely matters more for daily spread than explicit wind edges do. The E6 follow-up supports this. Giving the STGCN 4 hops and more width raises it to 0.135, statistically level with the U-Net. In v1 (34 fires, unregularised U-Net) the order was reversed. That earlier STGCN win came from a U-Net that was overfitting (train AUC 0.96, test 0.51; see D-004), so it does not hold.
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
6. **Use a shorter horizon or better labels.** The original plan's 6-hour horizon (GOES fire detections) or a dNBR-based burn-scar label would reduce label noise. This is where the 0.45 IoU target becomes plausible.
7. **Report threshold-free metrics.** Add average precision, and calibrate the threshold per fold, so results do not depend on validation-threshold transfer (see the BCE fold-2 collapse).
8. **Improve infrastructure.** Build and test the `Dockerfile`, add DVC for the data subset, and add CI running `pytest`.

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
| Deeper-STGCN search (follow-up) | `python train/tune_depth.py` | `configs/e6.yaml`, `eval/tuning_log_depth.md` |
| Results table and ablation chart | `python eval/summarize.py` | `eval/results_table.md`, `figures/ablation.png` |
| Figures | `python figures/make_figures.py` | `figures/adjacency.png`, `pipeline.png`, `spread_maps.png`, `demo_sequence.png` |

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
15. PyTorch Geometric (Fey & Lenssen, 2019) was the reference for the GCNConv maths. It was reimplemented here because PyG 2.8.1 does not import on PyTorch 2.16.
