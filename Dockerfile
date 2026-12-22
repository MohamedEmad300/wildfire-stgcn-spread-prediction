# Not built during the project (see DECISION_LOG D-003). Run with: docker run --gpus all ...
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["bash", "-c", "python data/download_subset.py && python data/build_cubes.py && python graphs/build_graphs.py && python -m pytest -q tests && for e in E1 E2 E3 E4 E5; do for f in 0 1 2 3 4; do python train/run.py --exp $e --fold $f; done; done && python eval/summarize.py && python figures/make_figures.py"]
