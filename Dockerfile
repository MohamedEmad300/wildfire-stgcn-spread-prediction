# Reproducible environment. Default build uses CPU PyTorch (small image, runs the tests and the
# evaluation scripts). For GPU training build with:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu132 -t wildfire-stgcn:gpu .
#   docker run --gpus all -v ${PWD}/data:/app/data wildfire-stgcn:gpu bash run_all.sh
FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url ${TORCH_INDEX} \
 && grep -v -E '^(torch==|torchvision==|--extra-index-url)' requirements.txt > /tmp/req.txt \
 && pip install --no-cache-dir -r /tmp/req.txt
COPY . .
CMD ["python", "-m", "pytest", "-q", "tests"]
