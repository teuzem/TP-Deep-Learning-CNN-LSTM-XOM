#!/usr/bin/env bash
set -e

python -m pip install --upgrade pip
python -m pip install -r requirements-cuda.txt

CUDA_TAG="${CUDA_TAG:-cu128}"
python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

python - <<'PY'
import torch
import tensorflow as tf

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("tensorflow", tf.__version__, "gpu", tf.config.list_physical_devices("GPU"))
PY
