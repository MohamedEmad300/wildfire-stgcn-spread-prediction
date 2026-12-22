#!/usr/bin/env bash
# Linux / Docker equivalent of run_all.ps1 (full pipeline). Prefer: dvc repro
set -e
python data/download_subset.py
python data/build_cubes.py
python graphs/build_graphs.py
python -m pytest -q tests
for e in E1 E2 E3 E4 E5; do for f in 0 1 2 3 4; do python train/run.py --exp $e --fold $f; done; done
python train/tune_depth.py && python eval/make_e6.py
python train/tune_corridor.py && python eval/make_e6.py E7
python eval/summarize.py
python eval/extent_iou.py
python data/s2_severity.py 6
python figures/make_figures.py
# Objective 2 (D-007): 6-hour horizon with GOES-17 + ERA5
python data/goes_6h.py 15 60
export WILDFIRE_HORIZON=6h
python graphs/build_graphs.py
for e in E1 E2 E3 E4; do for f in 0 1 2 3 4; do python train/run.py --exp $e --fold $f; done; done
python eval/summarize.py
python figures/make_figures.py
