# Real Estate AI Video Generator — GPU (CUDA) + CPU fallback
# Build:  docker build -t realestate-ai-video .
# Run GPU: docker run --gpus all -p 7860:7860 realestate-ai-video
# Run CPU: docker run -p 7860:7860 realestate-ai-video

FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    ffmpeg git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# PyTorch com CUDA 12.1 (ajuste o índice se a sua GPU exigir outra versão)
RUN pip install --no-cache-dir --break-system-packages \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 \
    && pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY . /app
RUN mkdir -p /app/outputs

EXPOSE 7860
CMD ["python3", "app.py"]
