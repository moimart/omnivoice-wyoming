FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    git \
    git-lfs \
    ffmpeg \
    libsndfile1 \
    curl \
    build-essential \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create a venv we control (avoids PEP 668 system-package restrictions)
RUN python3 -m venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
ENV VIRTUAL_ENV="/app/.venv"

# PyTorch (CUDA 12.8 build) — must be installed before omnivoice
RUN pip install --no-cache-dir \
    torch==2.8.0+cu128 torchaudio==2.8.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128

# OmniVoice + Wyoming protocol + HF hub for model caching
RUN pip install --no-cache-dir \
    omnivoice \
    wyoming \
    soundfile \
    "huggingface_hub[cli]"

# Copy server code
COPY wyoming_omnivoice/ /app/wyoming_omnivoice/
COPY scripts/ /app/scripts/

# Default voice and HF cache directories
RUN mkdir -p /app/voices /app/hf-cache

# OmniVoice loads weights through HuggingFace; persist them in this volume
ENV HF_HOME=/app/hf-cache
ENV HUGGINGFACE_HUB_CACHE=/app/hf-cache

EXPOSE 10300

ENTRYPOINT ["bash", "/app/scripts/run.sh"]
