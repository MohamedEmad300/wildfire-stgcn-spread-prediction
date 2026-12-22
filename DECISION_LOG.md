# Decision Log

## D-001 — Replace Earth Engine, FIRMS MAP_KEY and Weights & Biases with open-access alternatives

**Date:** 2026-12-21
**Status:** Accepted

### Context

The implementation plan relies on three registered services:

| Service | Purpose in the plan | Outcome |
|---|---|---|
| Google Earth Engine noncommercial project | Exports of Sentinel-2, SRTM, ESA WorldCover, ERA5-Land, GOES-16 | **Not approved in time** |
| NASA FIRMS MAP_KEY | VIIRS 375 m active-fire detections via API | **Not approved in time** |
| Weights & Biases account | Experiment tracking | **Not approved in time** |

The project schedule cannot wait for them, so every data source and tool that depended on them is replaced by an open-access equivalent that needs no account or key.

### Options considered

1. Wait for Earth Engine, the FIRMS MAP_KEY and W&B to be approved. Rejected: approvals did not arrive in time.
2. Use open, keyless alternatives: Planetary Computer / Copernicus Data Space / AWS Earth Search; the FIRMS archive / Earthdata / NOAA GOES on AWS; MLflow / TensorBoard / ClearML. **Chosen.**
3. Drop the affected components. Rejected: they are core to the pack.

### Decision

| Plan item | Original source | Replacement | Access |
|---|---|---|---|
| Sentinel-2 NDVI (pre-fire) and NBR for dNBR | EE `COPERNICUS/S2_SR_HARMONIZED` | Microsoft Planetary Computer STAC, collection `sentinel-2-l2a`. Fallback: AWS Earth Search `sentinel-2-l2a` | Public catalogue; PC assets signed with the `planetary-computer` package (anonymous tokens) |
| Elevation and slope | EE `USGS/SRTMGL1_003` | Planetary Computer `nasadem` (NASADEM, the reprocessed SRTM, 30 m). Slope computed locally from the DEM | Public |
| Land cover | EE `ESA/WorldCover/v200` | Planetary Computer `esa-worldcover` (2021 = v200) | Public |
| Weather (wind u/v, temperature, humidity) | EE `ECMWF/ERA5_LAND/HOURLY` | Open-Meteo Historical Weather API (`archive-api.open-meteo.com`, `models=era5_land`), hourly, 0.1°, queried at grid points over each fire | Free for non-commercial use, no key. Responses cached and versioned with DVC |
| GOES active fire | EE `NOAA/GOES/16/FDCF` | NOAA GOES on AWS, `noaa-goes16` bucket, product `ABI-L2-FDCF` | Public S3, no key |
| VIIRS 375 m active fire | FIRMS API with MAP_KEY | FIRMS yearly archive downloads (`firms.modaps.eosdis.nasa.gov/data/country/zips/viirs-snpp_<year>_all_countries.zip`; NOAA-20 equivalent where available) | Public download, no key |
| Experiment tracking | Weights & Biases | MLflow, local file store under the repository (`mlruns/`) | Local, no account |

Unchanged: the MTBS fire inventory comes from the public MTBS direct download, which never depended on these services.

Not adopted from the suggested options: Copernicus Data Space, NASA Earthdata Search and ClearML need an account, and they add nothing the chosen sources lack. TensorBoard can be used alongside MLflow for training curves if useful, but MLflow is the system of record.

### Consequences and deviations from the plan

1. **The weather dataset is still ERA5-Land, but served by a third party.** Open-Meteo relays ECMWF ERA5-Land. Wind arrives as speed and direction and is converted to u/v components locally. Weather (~9 km) is interpolated to the 375 m grid. Rejected alternatives:
   - Planetary Computer `era5-pds` **ends at 2020-12**, which does not cover a 2018–2023 study period.
   - Google ARCO-ERA5 stores one *global* field per hour (~2.35 MB per variable per hour). That would mean ~37 GB of downloads even at 6-hourly steps, to use a few cells per fire.
   - Copernicus CDS needs an account.
2. **Humidity.** Open-Meteo returns 2 m relative humidity and dewpoint directly, so no conversion is needed.
3. **The DEM is NASADEM instead of SRTMGL1.** NASADEM is a reprocessed SRTM with fewer voids, so this is equivalent for slope and elevation.
4. **Raster alignment moves from EE to local code.** Reprojection and resampling to the ~375 m grid are done locally with `rasterio`/`stackstac`/`odc-stac`. This costs local disk space and CPU but makes alignment fully reproducible from the repository.
5. **Sentinel-2 processing must be replicated.** The cloud masking and compositing that the harmonized EE collection did must be reproduced locally (SCL-band cloud mask, median composite). Pre-2022 and post-2022 L2A scenes have a processing-baseline offset (+1000 DN) that must be harmonised.
6. **Cache everything locally.** Downloaded and intermediate data live on drive D: and are versioned with DVC, as the plan already requires.
7. **Tracking terminology.** Wherever the plan says "Weights & Biases run", read "MLflow run". The experiment-ID, config and log traceability requirements are unchanged.
8. **GOES satellite choice is open.** The plan specifies GOES-16 (East). For a California study region, GOES-17 (West, operational 2019–2022) and GOES-18 (West, 2023 onward) have a better viewing angle. Both are in the same public AWS buckets. If adopted, record it as a separate decision.

### Verification

On 2026-12-21, each replacement endpoint was checked and returned data without credentials:

- Planetary Computer collections `sentinel-2-l2a`, `nasadem`, `esa-worldcover` and `era5-pds` (`era5-pds` ends 2020-12)
- AWS Earth Search `sentinel-2-l2a`
- `noaa-goes16` and `noaa-goes17` FDCF objects
- ARCO-ERA5 Zarr metadata (later rejected; see consequence 1)
- Open-Meteo ERA5-Land hourly request (Camp Fire location, 2018-11-08)
- FIRMS VIIRS S-NPP 2020 yearly archive (~368 MB)
- MTBS direct download

---

## D-002 — Low-storage data strategy and 3-hourly GOES sampling

**Date:** 2026-12-21
**Status:** Accepted

### Context

The laptop has 45.8 GB free on C: and 240.6 GB free on D:. A naive approach would download full-disk GOES scans and whole satellite scenes and keep every derived artifact. Estimated cost: 400+ GB of downloads and 35+ GB on disk. The goal is to keep downloads and storage small without changing what the experiments measure.

### Options considered

1. Download full scenes or the full dataset. Rejected: tens to hundreds of GB on a laptop.
2. Use a seeded subset and read only the needed bytes with HTTP range reads. **Chosen.**
3. Use cloud compute. Rejected: no approved cloud account.

### Decision

**Location**
- Everything (virtual environment, data, DVC cache, checkpoints, MLflow runs, temp files) lives on D:.
- pip runs with `--no-cache-dir`.

**GOES**
- Use the CONUS product `ABI-L2-FDCC` (~0.4 MB per file) instead of full disk `ABI-L2-FDCF` (~3 MB).
- Sample **one scan every 3 hours** (8 per day). That is two scans per 6-hour label window, and they combine with VIIRS overpasses.
- Each file is read in memory and cropped to the fire's bounding box; raw files are never kept.

**FIRMS**
- Download one yearly archive at a time, filter it to the study region and delete it.

**Raster data**
- Sentinel-2, DEM and land cover are read through COG overviews close to the 375 m model grid and cropped to each fire's bounding box. No full scenes are downloaded.
- High-resolution (20 m) Sentinel-2 NBR is fetched only for the 2–3 fires shown in the dNBR figures.

**Storage format**
- One compressed file per fire holds all layers on the 375 m grid at 6-hourly steps. Values are float16, except masks, which are uint8.

**Graphs**
- Each 6-hour snapshot is saved once per fire. Four-snapshot samples are assembled by the dataset class when loaded, which avoids 4× duplication from overlapping windows.
- The graph dataset remains loadable without the export pipeline.

**U-Net crops**
- Crops are generated on the fly from the per-fire files and never saved.

**Checkpoints**
- A checkpoint is written every epoch, but only `last.pt` and `best.pt` are kept per run. Training can still resume, and the best weights per fold are preserved.

**MLflow**
- Logs metrics, configs and final weights, with no per-epoch artifacts.

**DVC**
- Version processed per-fire files and graphs only, never raw downloads.
- Cache link type: `hardlink`, so DVC keeps no duplicate copies.

**Docker**
- The image is built once at the end to verify the Dockerfile, then removed. First confirm that Docker Desktop stores its disk image on D:.

### Expected footprint

| | Download | Kept on disk |
|---|---|---|
| Software | ~2.4 GB | ~5 GB |
| GOES (CONUS, 3-hourly, ~1,000 fire-days) | ~3.5 GB | ~0 (crops only) |
| FIRMS VIIRS (S-NPP 2018–2023, NOAA-20 2020–2023) | ~3.7 GB | <0.1 GB |
| Sentinel-2, DEM, land cover | ~1.5–3.5 GB | <0.5 GB |
| Weather (Open-Meteo), MTBS | ~0.3 GB | <0.3 GB |
| Graphs, models, logs | — | ~1–1.5 GB |
| **Total** | **~11–13 GB** | **~7–8 GB** |

### Consequences

- At 3-hourly sampling, GOES can miss short-lived detections between scans. Labels may be slightly less accurate during very rapid spread. This is a limitation to report in the error analysis (sparse or delayed detections).
- Deviations from the plan's wording, which do not change what is measured:
  - Graph samples are stored as single snapshots rather than as pre-assembled 4-snapshot `Data` objects.
  - Only the latest and best checkpoints are retained.

---

## D-003 — 24-hour deadline: switch to WildfireSpreadTS, next-day horizon, reduced scope

**Date:** 2026-12-21
**Status:** Accepted. Supersedes the data-pipeline parts of D-001 and D-002.

### Context

The project must be finished within 24 hours. Two things rule out the plan's own data pipeline (GOES, FIRMS, Sentinel-2, ERA5 alignment) in that window: the download speed (~1.7 MB/s measured) and the build/debug time.

### Options considered

1. Keep the 6-hour GOES pipeline from D-002. Rejected: ingestion and alignment would not fit the 24-hour deadline.
2. Use the pre-aligned daily WildfireSpreadTS dataset, with a next-day horizon. **Chosen.**
3. Use a simulator-generated (synthetic) spread dataset. Rejected: weak external validity.

### Decision

**Data**
- Use **WildfireSpreadTS** (Gerard et al., NeurIPS 2023 Datasets & Benchmarks; Zenodo record 8006177). It contains 607 US fires from 2018–2021 on a pre-aligned 375 m grid, daily. Layers include:
  - VIIRS active fire
  - NDVI
  - GRIDMET weather (wind speed and direction, temperature, humidity, precipitation, ERC, PDSI)
  - slope, aspect and elevation
  - MODIS land cover
- Only a subset is downloaded, using HTTP range reads on the 48 GB zip (`data/download_subset.py`): fires with 6–30 days, first 12 days each, seeded shuffle (seed 42), 1.5 GB budget. Result: **35 fires, 418 daily files**.

**Prediction horizon**
- The **prediction step is 1 day, not 6 hours**, because the dataset is daily.
- Inputs are 4 daily snapshots (days t−3..t). The label is "unburned at t, detected burning at t+1".

**Front zone**
- The front zone is cells within **5 cells (~1.9 km)** of the cumulative burned area at t. At 5 cells it captures ~61% of next-day new burn in a sample of 11 fires; 3 cells captured 53%.
- New burn further away (spotting or new ignitions) is outside the scored region for **all** models.

**Wind edges**
- Wind uses GRIDMET wind direction, which is the direction the wind blows **from**. The travel direction is from + 180°. The `tests/test_wind_direction` unit test verifies this.
- Wind speed is divided by 10 m/s before applying λ (λ = 1).

**GCN layer**
- GCNConv is implemented in `models/nets.py` with the same maths as PyG's: self-loops, symmetric normalisation and edge weights.
- PyG 2.8.1 (latest) fails to import on PyTorch 2.16 because `torch.jit.script` was removed.

**Tracking**
- MLflow uses a SQLite backend (`mlflow.db`); the file store is deprecated.

**Dropped or reduced**
- DVC: the dataset is a fixed public DOI and the subset is deterministic (seeded) instead.
- Docker build: a Dockerfile is provided but not built.
- dNBR maps: dropped.
- 3 STGCN tuning cycles: dropped; defaults are fixed in `configs/experiments.yaml` before any test result was seen.
- NeighborLoader: not needed, since graphs have hundreds to a few thousand nodes.

### Consequences

- The results answer next-day spread, not 6-hour spread. They are not comparable to the plan's 6-hour framing.
- With ~7 fires per fold, statistical power is low. Paired t-tests over 5 folds will rarely reach p < 0.05.
- Targets are reported as measured, met or not.

---

## D-004 — v2: more fires, extra inputs, U-Net overfitting fix, three tuning cycles

**Date:** 2026-12-21
**Status:** Accepted

### Context

The v1 results missed two of the three targets. A diagnosis found:

- A no-learning baseline that predicts "unburned cell within 1 cell of the burned area" scores IoU 0.071; the v1 STGCN scored 0.114.
- The U-Net (0.037) scored *below* that baseline. Diagnosis on fold 2 showed classic **overfitting**: AUC 0.96 on training fires, 0.51 on test fires, compared with 0.60 for distance-to-fire ranking. With whole-raster context and ~150 samples, it memorises where each training fire spread.
  - Training on full rasters instead of crops did not fix it.
  - Neither did GroupNorm.
  - Nor did a smaller network.

### Options considered

1. Report the v1 results as they are. Rejected: the U-Net baseline was broken (overfitting), so the comparison was not fair.
2. Add more fires and extra inputs, regularise the U-Net, and run tuning cycles selected on validation only. **Chosen.**
3. Change the architecture first. Deferred: fix the baseline and the data before touching the model.

### Decision

1. **More data.** The subset budget is raised to 4.0 GB, giving **92 fires** with the same seeded selection. The v1 list is kept as `data/raw/wsts_subset_fires_v1_35.json`.
2. **Extra inputs**, already in the downloaded files:
   - VIIRS M11/I1/I2
   - next-day forecast precipitation, wind speed, wind direction (sin/cos), temperature and specific humidity

   This gives 45 channels per snapshot instead of 35. On the 34-fire folds, the STGCN's mean validation IoU went from 0.121 to 0.134.
3. **U-Net regularisation:**
   - random horizontal and vertical flips, with wind, aspect and forecast-wind directions transformed consistently
   - random 128×128 crops
   - weight decay 1e-4
   - base width 16
   - GroupNorm

   The final U-Net regime is chosen on mean **validation** IoU in tuning cycle 1 (`train/tune.py`).
4. **Three tuning cycles** (coordinate search) on mean validation IoU over the 5 folds. Test metrics are not used:
   - STGCN cycle 1: learning rate
   - STGCN cycle 2: focal α × γ
   - STGCN cycle 3: wind λ
   - U-Net: training regime, then learning rate

   Tuning ran on the 34-fire data to fit the deadline. The selected settings are then fixed for the final E1–E5 runs on 92 fires.

### Disclosure

While diagnosing the U-Net failure, test-fold IoU and AUC for folds 1–2 were inspected. That is how the collapse was noticed: test AUC ≈ 0.5. To limit the effect, the choice between the plain and the regularised U-Net is made on validation IoU only. Overfitting was also confirmed independently by the train-vs-held-out AUC gap. Validation IoU on folds 1–2 also favoured the regularised version: 0.141 vs 0.123.

The README's earlier claim that "only 61% of new burn inside the front zone lowers IoU" was wrong. Cells outside the zone are not scored, so they limit coverage, not IoU.

Tuning on the 5 rotating validation folds means every fire informs hyperparameter selection in some fold. This is a known limitation of non-nested CV.

### Consequences

The U-Net becomes a strong baseline, which changes the main conclusion: the U-Net beats the 2-layer STGCN (see D-005). Tuning is not nested, which is listed as a limitation.

## D-005 — Follow-up E6: deeper STGCN, added after the U-Net won

**Date:** 2026-12-22
**Status:** Accepted (reported as a follow-up, not as a replacement for E2)

### Context

In the final v2 runs, the regularised U-Net (E1, IoU 0.143) beat the planned STGCN (E2, 0.115) in all 5 test folds (paired p = 0.014). The likely cause is receptive field. A 2-layer GCN sees about 2 cells (~750 m); the U-Net sees the whole fire.

### Options considered

1. Stop and report that the U-Net wins. Kept as the primary result.
2. A deeper STGCN with a larger receptive field. **Chosen**, as a disclosed follow-up.
3. A hybrid CNN encoder plus GCN, or GAT / graph transformer layers. Not done because of time; listed under Next steps in the README.

### Decision

- Add optional extra residual GCN layers with LayerNorm to `STGCN` (`layers`, default 2). The default is identical to the original model, so old checkpoints still load.
- Choose depth and width on mean **validation** IoU over the 5 folds (`train/tune_depth.py`). The grid was (layers, hidden) ∈ {(4, 64), (4, 128), (6, 128)}, on top of the tuned E2 settings. **(4, 128) was selected** (val 0.166).
- E6 is the selected configuration's runs (`eval/make_e6.py`). They have the same seed and config, so they were copied rather than retrained.
- The ablations E3–E5 were **not** rerun on the deeper model because of time.

### Disclosure

This experiment was designed **after** test results showed the U-Net ahead. Selecting on validation limits the bias, but the decision to try it was informed by the test outcome. It is therefore reported as a follow-up, and E2 remains the pre-planned main model.

### Result

| Comparison | Mean ΔIoU | p |
|---|---|---|
| E6 vs E2 | +0.020 | 0.23 |
| E6 vs E1 | −0.008 | 0.67 |

E6 reached IoU 0.135 ± 0.017. It is statistically tied with the U-Net and has the highest AUC (0.821). Neither the 0.45 target nor the "+0.03 over U-Net" target is met.

### Consequences

The primary model E2 stays as pre-registered. E6 is reported separately as a follow-up and leads to the corridor experiment in D-006.


## D-006 — Alignment with Project Pack 2: wind corridors, PyG, Sentinel-2 burn severity, DVC/Docker, extent IoU

**Date:** 2026-12-22
**Status:** Accepted

### Context

A check against Project Pack 2 found these gaps:
- no burn-severity maps
- no Sentinel-2 data
- PyTorch Geometric not used
- DVC not used
- Docker not built
- ADRs missing "Options"
- "graph > grid" not shown
- the IoU ≥ 0.45 bar not discussed against the evaluation convention

The time box was 3 hours.

### Options considered

1. Do the full 6-hour GOES pipeline (Objective 2 verbatim). Rejected for the time box: about 1 day of work. It stays under Next steps, with the rationale in D-003.
2. Close the cheaper gaps and add one disclosed follow-up model aimed at "graph > grid". **Chosen.**
3. Report the gaps only. Rejected: several are quick to fix.

### Decision

1. **E7: wind-corridor edges.** Long-range directed edges 2–8 cells away along the 8 compass directions. The weight is `max(0, cos θ) · wind speed / distance`, so edges carry weight only when they point downwind. They are added on top of the E6 model. Corridor distances ({2,4} vs {2,4,8}) are chosen on mean **validation** IoU (`train/tune_corridor.py`); test metrics are not used.
2. **PyG.** The STGCN now uses `torch_geometric.nn.GCNConv`, imported through `models/pyg_compat.py`. PyG 2.8.1 calls `torch.jit.script` at import, which PyTorch 2.16 removed; the shim replaces it with an identity decorator because TorchScript is not used. The reference GCNConv used to train E1–E7 is kept. A unit test shows it is numerically identical to PyG's layer with shared weights (max difference 0.0 in fp32), so the reported results are unaffected.
3. **Sentinel-2 burn severity.** dNBR is computed from Sentinel-2 L2A, bands B08 and B12, with SCL cloud and shadow masking. Data comes from the keyless Earth Search STAC API on AWS open data, reading only the burned-extent window from 40 m COG overviews. It covers the held-out fires with the most spread (`data/s2_severity.py`). This is used for the severity maps and to characterise hits, misses and false alarms. It is not a model input.
4. **Secondary extent IoU.** Burned extent at t+1 (cumulative) is reported next to the primary new-burn IoU, together with a persistence baseline (`eval/extent_iou.py`).
5. **Reproducibility.**
   - DVC pipeline `dvc.yaml`. Large data uses `cache: false`, so DVC tracks hashes and dependencies without copying ~13 GB into a cache.
   - Docker image that builds with CPU PyTorch by default and with CUDA via a build argument, and runs the tests.
   - `run_all.sh`.
6. **"Options considered"** sections added to D-001 to D-005.
7. The pack's "k-NN edges" are our 8-neighbour proximity edges: k-NN on the grid with k = 8.

### Disclosure

E7, like E6, was designed after the test results showed the U-Net ahead. It is reported as a follow-up; E2 remains the pre-registered main model.

### Result

| Item | Outcome |
|---|---|
| E7 (wind corridors 2/4/8, selected on validation) | Test IoU 0.133 ± 0.013. vs E6: −0.002 (p = 0.83). vs U-Net: −0.010 (p = 0.53). No gain; the "graph > grid by 0.03" target is not met. |
| PyG swap | Every saved model reproduces its recorded test IoU through PyG GCNConv to within 2e-4 (mixed-precision rounding). |
| Extent IoU | Every model is ≥ 0.82, but persistence (no spread) scores 0.911, so the metric does not separate the models and is not counted as meeting the 0.45 target. |
| Sentinel-2 dNBR | Usable for 5 of 6 fires; one was excluded for smoke or cloud. 38–78% of E7 false-alarm cells show a burn signal (dNBR ≥ 0.10), which is evidence of VIIRS under-detection, i.e. label noise. |
| Docker | Image builds and runs the 5 tests (CPU). |
| DVC | `dvc dag` validates the 10-stage pipeline. |

## D-007 — Objective 2: 6-hour horizon with GOES-17 fire detections

**Date:** 2026-12-22
**Status:** Accepted

### Context

Objective 2 asks for spread prediction 6 hours ahead. The main study is next-day (D-003), because WildfireSpreadTS is daily and no public 375 m fire product exists at 6-hour steps.

### Options considered

1. Leave Objective 2 for future work. Rejected: it is a stated objective.
2. A 12-hour horizon from VIIRS day/night passes. Rejected: it does not match the objective.
3. GOES fire detections at 6-hour steps on a subset of fires, reusing the whole modelling pipeline. **Chosen.**

### Decision

- Implement `data/goes_6h.py`:
  - GOES-17 ABI FDCC fire detections, union per 6-hour UTC window, sampled hourly
  - nearest-pixel sampling at 375 m cell centres with the GOES-R fixed-grid projection, verified against the PUG example to 1e-8 rad
  - ERA5 hourly wind from Open-Meteo, as the window vector mean
  - WildfireSpreadTS daily features
  - burned state = GOES cumulative ∪ VIIRS burned area up to the previous day
- Use 15 western fires from 2019–2021 with GOES-West coverage (seeded selection).
- Switch all paths with `WILDFIRE_HORIZON=6h`, so the graph, model and evaluation code is unchanged.
- Reuse the next-day tuned settings and do not retune, because of time. Run E1–E4 × 5 folds.
- Training ran two processes at a time: RAM was the limit, at about 6–7 GB per 6-hour process.

### Result

| Comparison (6 h) | Mean ΔIoU | p |
|---|---|---|
| E2 STGCN (0.050) vs E1 U-Net (0.022) | +0.028 | 0.36 |
| E2 vs E3 (focal vs BCE) | +0.012 | 0.12 |
| E2 vs E4 (wind vs k-NN only) | −0.001 | 0.77 |

None of the three targets is met. At 6 hours the STGCN–U-Net ranking reverses from next-day, but the difference is not significant with 3 fires per fold, and one fold dominates the variance.

### Consequences

- The README reports both horizons; the next-day study remains the main result.
- Scaling the 6-hour study (more fires, its own tuning, GOES+VIIRS label fusion) is the first next step.
