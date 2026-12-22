# Wildfire GNN Project — Technical Implementation Plan

## 1. Completion criteria

The technical implementation is complete when:

- The STGCN is evaluated on held-out fires and its results are reproducible from the repository.
- The target performance is assessed against the following project goals:
  - STGCN IoU of at least 0.45.
  - STGCN IoU at least 0.03 higher than the U-Net baseline.
  - Focal loss IoU at least 0.02 higher than BCE.
- All targets are reported honestly. If a target is not achieved, document the measured result and investigate why rather than adjusting the evaluation procedure.
- The repository contains the code, configurations, experiment outputs, model weights, and instructions needed to reproduce the reported results.

## 2. Hardware and implementation constraints

- Available hardware: one laptop with an NVIDIA RTX 4050 GPU and 6 GB VRAM.
- Design the pipeline to fit this memory limit:
  - Use mixed precision where appropriate.
  - Process one fire or time window per batch.
  - Use small image crops and modest batch sizes for the U-Net.
  - Use `NeighborLoader` for graph samples that are too large to fit in memory.
- Keep the implementation modular and make each major stage runnable independently.
- Fix and record random seeds for Python, NumPy, PyTorch, and CUDA.
- Prefer cached and versioned intermediate data so that Earth Engine exports do not need to be repeated unnecessarily.

## 3. Environment and repository

### Tasks

- [ ] Create a private Git repository with the following structure:

```text
data/
graphs/
models/
train/
eval/
configs/
figures/
paper/
```

- [ ] Install a CUDA-compatible build of PyTorch and the required packages:
  - `torch_geometric`
  - `torchvision`
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `rasterio`
  - `earthengine-api`
  - `geemap`
  - `matplotlib`
  - `wandb`
  - `dvc`
- [ ] Pin package versions in `requirements.txt`.
- [ ] Create a `Dockerfile` for a reproducible environment.
- [ ] Implement a shared seed utility and use it in every training and evaluation script.
- [ ] Configure a Weights & Biases project for experiment tracking.
- [ ] Configure a DVC remote for dataset versioning.
- [ ] Register an Earth Engine noncommercial project and request a FIRMS map key.
- [ ] Record the operating system, CUDA version, GPU model, and relevant package versions.

### Acceptance checks

- [ ] `torch.cuda.is_available()` returns `True` in the intended environment.
- [ ] The repository can be cloned and its environment can be recreated from the documented instructions.
- [ ] A small smoke test can run without requiring the full dataset.

## 4. Data pipeline

### 4.1 Region and fire selection

- [ ] Select one geographic region (for example, California) and a study period (for example, 2018–2023).
- [ ] Obtain the fire inventory from MTBS and apply a documented minimum fire-size threshold.
- [ ] Record the selected region, date range, fire-selection criteria, and exclusions in a decision record.
- [ ] Keep the selected study region fixed for the main experiments unless a documented data issue makes that impossible.

### 4.2 Spatial grid and static features

- [ ] Define a grid with approximately 375 m cells over each fire's bounding box plus a buffer.
- [ ] Export pre-fire Sentinel-2 NDVI composites using `COPERNICUS/S2_SR_HARMONIZED`.
- [ ] Export elevation and slope using `USGS/SRTMGL1_003`.
- [ ] Export land cover using `ESA/WorldCover/v200`.
- [ ] Align all raster layers to the same grid, projection, resolution, and extent.

### 4.3 Dynamic features

- [ ] Export hourly weather from `ECMWF/ERA5_LAND/HOURLY`:
  - Wind u and v components.
  - Temperature.
  - Humidity.
- [ ] Resample weather data to six-hour steps.
- [ ] Obtain active-fire detections from `NOAA/GOES/16/FDCF` and FIRMS VIIRS 375 m.
- [ ] Rasterise active-fire detections onto the common grid.
- [ ] Build a six-hourly burn state for each cell. A cell is considered burned/burning if a detection has occurred at or before time `t`.
- [ ] Define the prediction label as `y = 1` when a cell is unburned at time `t` and burns during `(t, t + 6 h]`.
- [ ] Build a front-zone mask containing cells within a documented distance of the current fire front.
- [ ] Calculate feature-normalisation statistics using training fires only, then apply those statistics to validation and test fires.
- [ ] Cache Earth Engine exports and version raw and processed data with DVC.

### Acceptance checks

- [ ] Each fire has aligned static and six-hourly dynamic GeoTIFF layers.
- [ ] Labels and front-zone masks are generated and validated.
- [ ] Missing values, invalid timestamps, grid alignment, and class balance are checked.
- [ ] No validation or test fire contributes to feature-normalisation statistics.

## 5. Graph construction

### Tasks

- [ ] Represent grid cells inside the front zone as graph nodes.
- [ ] Construct node features from the static features and dynamic features at time `t`.
- [ ] Add spatial proximity edges using eight-neighbour connectivity or a documented k-nearest-neighbour alternative.
- [ ] Add directed wind edges. Define the wind-edge weight as:

\[
w_{\text{wind}} = \max(0, \cos(\theta)) \times \text{wind speed}
\]

where `theta` is the angle between the wind direction and the displacement from the source node to the destination node.

- [ ] Recompute wind edges at each six-hour step.
- [ ] Combine proximity and wind information using:

\[
w_{\text{final}} = w_{\text{proximity}} + \lambda w_{\text{wind}}
\]

- [ ] Use `lambda = 0` for the k-NN-only ablation.
- [ ] Package each sample as four consecutive snapshots (24 hours of input) and the next-step label.
- [ ] Save graph samples as PyTorch Geometric `Data` objects.
- [ ] Assign entire fires to folds. Never split cells or time windows from the same fire across train, validation, and test partitions.
- [ ] Create five fire-grouped folds.
- [ ] Plot at least one graph over its geographic map and verify that directed wind edges are consistent with the wind direction.

### Acceptance checks

- [ ] The graph dataset is saved and can be loaded independently of the data-export pipeline.
- [ ] Five fire-grouped folds are defined and checked for fire-level leakage.
- [ ] A sample adjacency visualization is available.
- [ ] Node features, edge indices, edge weights, timestamps, and labels pass shape and validity checks.

## 6. U-Net baseline

### Tasks

- [ ] Rasterise the same input features used by the graph model into image channels.
- [ ] Stack the four temporal snapshots as additional channels.
- [ ] Train a small U-Net using 128×128 crops around the fire front.
- [ ] Keep batch size at or below 8, subject to the 6 GB VRAM limit.
- [ ] Use the same folds, loss options, front-zone scoring region, and evaluation metrics as the STGCN.
- [ ] Log IoU, F1, and AUC for every fold in Weights & Biases before tuning the STGCN.

### Required output

**Experiment E1 — U-Net baseline**

- Per-fold IoU, F1, and AUC.
- Mean and standard deviation across folds.
- Model configuration, checkpoints, logs, and experiment identifier.

The U-Net result is the baseline against which the STGCN is compared.

## 7. STGCN implementation

### Model design

- [ ] Implement an object-oriented STGCN model.
- [ ] Apply two `GCNConv` layers with hidden dimension 64 to each temporal snapshot.
- [ ] Pass wind-aware edge weights to `GCNConv`.
- [ ] Use a GRU across the four snapshots.
- [ ] Use a linear prediction head to produce one logit per node.
- [ ] Keep the initial design to two GCN layers to reduce the risk of over-smoothing.
- [ ] Inspect node embeddings to check for representation collapse.
- [ ] Record the model-selection rationale in a decision record, including the considered alternative of GraphSAGE plus a Transformer.
- [ ] Unit-test tensor shapes and forward/backward execution on a small synthetic graph.
- [ ] Test the model on one real fire within the available 6 GB VRAM.

### Acceptance checks

- [ ] The model completes a forward pass and backward pass.
- [ ] Output logits align with the target nodes.
- [ ] Edge weights are used as intended.
- [ ] The model can process a real sample within the hardware limit.

## 8. Training and experiment management

### Tasks

- [ ] Use focal loss as the primary loss:
  - `alpha = 0.25`
  - `gamma = 2`
  - Apply the loss to front-zone nodes only.
- [ ] Implement BCE as the alternative loss for the loss ablation.
- [ ] Use mixed precision with `torch.autocast` and `GradScaler` where supported.
- [ ] Use one fire or time window per batch.
- [ ] Use `NeighborLoader` for very large graph samples when required.
- [ ] Use the Adam optimiser.
- [ ] Apply early stopping based on validation IoU.
- [ ] Save a checkpoint every epoch.
- [ ] Tune learning rate, hidden size, focal-loss gamma, and wind weight `lambda` using validation folds only.
- [ ] Run three documented STGCN iteration cycles, retaining the configurations and outcomes of each.
- [ ] Select the decision threshold that maximises validation F1 and apply it unchanged to the test data.
- [ ] Use one configuration file and one Weights & Biases run per experiment.
- [ ] Assign every experiment a stable experiment ID.

### Required output

**Experiment E2 — Main STGCN**

- Best STGCN configuration and per-fold checkpoints.
- Per-fold IoU, F1, and AUC.
- Configuration files, logs, threshold-selection record, and experiment identifier.
- Mean and standard deviation across folds.

## 9. Evaluation and ablation studies

### Evaluation protocol

- [ ] Evaluate all models on the same held-out fires and front-zone cells.
- [ ] Use IoU and F1 as primary metrics and AUC-ROC as a secondary metric.
- [ ] Run five-fold cross-validation grouped by fire.
- [ ] Report mean ± standard deviation.
- [ ] Use paired t-tests across folds for STGCN versus U-Net and for the planned ablations, with `p < 0.05` as the stated significance criterion.
- [ ] Verify that no fire appears in more than one partition within a fold.
- [ ] Record the metric and statistical-test choices in the decision log.
- [ ] Preserve the test set as an evaluation-only resource. Do not tune model parameters or thresholds on test results.

### Required experiments

| ID | Comparison | Required reporting |
|---|---|---|
| E1 | U-Net baseline | IoU, F1, AUC per fold |
| E2 | STGCN with focal loss, wind edges, and four snapshots | IoU, F1, AUC per fold; compare against targets |
| E3 | Focal loss vs. BCE | IoU difference and supporting metrics |
| E4 | Wind edges vs. k-NN-only edges (`lambda = 0`) | IoU difference and supporting metrics |
| E5 | Four snapshots vs. one snapshot | IoU difference and supporting metrics |

### Error analysis

- [ ] Inspect errors around rapid wind shifts.
- [ ] Inspect errors near fire boundaries.
- [ ] Inspect cases with sparse or delayed active-fire detections.
- [ ] Document examples where the model performs well and poorly.
- [ ] Report negative or inconclusive ablation outcomes rather than omitting them.

## 10. Maps and visual outputs

- [ ] Convert node predictions back to the spatial grid.
- [ ] Produce predicted-versus-true six-hour spread overlays for two or three held-out fires.
- [ ] Create a step-by-step prediction sequence for one held-out fire for the demonstration.
- [ ] Compute dNBR burn-severity maps for the same fires using pre-fire NBR minus post-fire NBR from Sentinel-2.
- [ ] Create a pipeline diagram showing data → graph → STGCN → spread map.
- [ ] Create an ablation bar chart.
- [ ] Create a sample adjacency figure showing wind-aware edges over the map.

### Required outputs

- Sample adjacency figure.
- Pipeline diagram.
- Predicted-versus-true spread maps.
- dNBR maps.
- Ablation chart.
- Demonstration sequence.

All maps must identify the fire, time window, prediction horizon, and whether the fire is part of training, validation, or held-out evaluation. Do not present training-fire maps as held-out examples.

## 11. Reproducibility and release checks

- [ ] Ensure every table and figure can be generated by a script.
- [ ] Document the exact command for generating each result.
- [ ] Pin dependencies and ensure the Docker image builds.
- [ ] Fix and record seeds.
- [ ] Save the best weights for every fold.
- [ ] Version data and relevant intermediate artifacts with DVC.
- [ ] Add a smoke test that runs the complete pipeline on one small fire.
- [ ] Verify the pipeline from a clean environment or fresh clone.
- [ ] Reproduce the main results table from the repository using the documented commands.
- [ ] Ensure every reported number can be traced to an experiment ID, configuration, and log.

## 12. Results register

Maintain a results register as experiments are completed.

| Result | Contents | Target or validation check | Intended use |
|---|---|---|---|
| E1 U-Net | IoU, F1, AUC per fold | Logged before STGCN tuning | Main results table |
| E2 STGCN | IoU, F1, AUC per fold | IoU ≥ 0.45; ≥ 0.03 above E1; report statistical test | Main results table and abstract |
| E3 Loss ablation | Focal vs. BCE IoU difference | Focal ≥ 0.02 above BCE is the target | Ablation table and chart |
| E4 Edge ablation | Wind edges vs. k-NN-only | Report whether wind edges help | Ablation table and chart |
| E5 Temporal ablation | Four vs. one snapshot | Report whether temporal input helps | Ablation table and chart |
| Spread maps | Predictions vs. ground truth for 2–3 held-out fires | Captioned and genuinely held out | Results figures and demo |
| Burn-severity maps | dNBR for the same fires | Captioned | Results figures |
| Pipeline diagram | Data → graph → STGCN → map | Must match implementation | Methodology |
| Sample adjacency | Graph and wind edges over map | Directions checked against wind | Methodology |
| Experiment tracking | Configurations, logs, experiment IDs | All reported results traceable | Reproducibility |
| Repository | Code, environment, data references, weights, scripts | Main table reproducible from documented commands | Repository link |

## 13. Technical completion checklist

- [ ] Environment builds and detects the GPU.
- [ ] Data sources, exports, labels, and masks are documented and validated.
- [ ] Data are aligned, versioned, and split by fire.
- [ ] Graph construction and wind-edge direction are validated.
- [ ] U-Net baseline E1 is complete.
- [ ] STGCN E2 is trained and evaluated.
- [ ] Ablations E3, E4, and E5 are complete.
- [ ] Five-fold results and statistical tests are reported.
- [ ] Error analysis is complete.
- [ ] Maps, diagrams, and demo sequence are generated.
- [ ] Model weights, configurations, logs, and experiment IDs are saved.
- [ ] A clean-environment reproduction check succeeds.
- [ ] Performance targets are either met or transparently reported as unmet.
