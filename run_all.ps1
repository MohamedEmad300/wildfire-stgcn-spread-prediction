# Full pipeline (v2): data -> graphs -> tuning (validation only) -> E1..E5 x 5 folds -> tables -> figures
# Note: tuning for the reported results was run on the 34-fire v1 subset (D-004):
#   python data/build_cubes.py data/raw/wsts_subset_fires_v1_35.json ; python graphs/build_graphs.py ; python train/tune.py
# then the data was rebuilt with all 92 fires for the final runs below.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
& $py data\download_subset.py
& $py data\build_cubes.py data\raw\wsts_subset_fires_v1_35.json
& $py graphs\build_graphs.py
& $py train\tune.py
& $py data\build_cubes.py
& $py graphs\build_graphs.py
& $py -m pytest -q tests
foreach ($e in "E1","E2","E3","E4","E5") { foreach ($f in 0..4) { & $py train\run.py --exp $e --fold $f } }
# Follow-up (D-005): deeper STGCN, depth/width chosen on validation; the selected runs become E6
& $py train\tune_depth.py
& $py eval\make_e6.py
# Follow-up (D-006): wind-corridor edges on top of E6, chosen on validation; the selected runs become E7
& $py train\tune_corridor.py
& $py eval\make_e6.py E7
& $py eval\summarize.py
& $py eval\extent_iou.py
& $py data\s2_severity.py 6
& $py figures\make_figures.py
# Objective 2 (D-007): 6-hour horizon with GOES-17 + ERA5
& $py data\goes_6h.py 15 60
$env:WILDFIRE_HORIZON = "6h"
& $py graphs\build_graphs.py
foreach ($e in "E1","E2","E3","E4") { foreach ($f in 0..4) { & $py train\run.py --exp $e --fold $f } }
& $py eval\summarize.py
& $py figures\make_figures.py
Remove-Item Env:WILDFIRE_HORIZON
