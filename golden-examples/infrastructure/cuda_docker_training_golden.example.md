---
id: "cuda_docker_training_golden"
source_url: "https://github.com/unslothai/unsloth/blob/main/Dockerfile"
tags: ["infrastructure", "docker", "cuda", "training", "flash-attention"]
---

## Problem
Create a Docker image for ML training with CUDA, Flash Attention 2, and the full Unsloth stack.
- Multi-stage build for smaller image
- Proper CUDA/cuDNN setup
- Flash Attention compilation
- Non-root user for security

## Solution
```dockerfile
# path: docker/Dockerfile.training
# Stage 1: Build Flash Attention
FROM nvidia/cuda:12.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"

RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3-pip git ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Create venv
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install PyTorch first
RUN pip install --no-cache-dir \
    torch==2.2.0 \
    packaging \
    ninja

# Build Flash Attention 2
RUN pip install --no-cache-dir flash-attn --no-build-isolation

# Stage 2: Runtime
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3-pip git \
    && rm -rf /var/lib/apt/lists/*

# Copy venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install training dependencies
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Install Unsloth
RUN pip install --no-cache-dir \
    "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" \
    xformers

# Create non-root user
RUN useradd -m -u 1000 trainer
USER trainer
WORKDIR /home/trainer

# Environment for training
ENV HF_HOME=/home/trainer/.cache/huggingface
ENV TRANSFORMERS_CACHE=/home/trainer/.cache/huggingface
ENV WANDB_DIR=/home/trainer/.cache/wandb

# Default command
CMD ["python3", "-c", "import unsloth; print('Unsloth ready!')"]
```

```txt
# requirements.txt
torch>=2.2.0
transformers>=4.40.0
datasets>=2.18.0
trl>=0.8.0
peft>=0.10.0
bitsandbytes>=0.43.0
wandb>=0.16.0
accelerate>=0.28.0
sentencepiece
protobuf
```

```bash
# Build and run
docker build -t ghostshell-training:latest -f docker/Dockerfile.training .

# Run with GPU access
docker run --gpus all -it \
    -v $(pwd)/data:/home/trainer/data \
    -v $(pwd)/models:/home/trainer/models \
    -v ~/.cache/huggingface:/home/trainer/.cache/huggingface \
    ghostshell-training:latest
```

## Key Techniques
- **Multi-stage build**: Builder compiles Flash Attention, runtime image is smaller
- **CUDA arch list**: `8.0;8.6;8.9;9.0` covers A100, RTX 3090/4090, H100
- **Runtime base**: `cuda:12.1-runtime` vs `devel` reduces image size
- **Non-root user**: Security best practice for containerized training
- **Cache mounts**: Persist HuggingFace and WandB caches across runs
