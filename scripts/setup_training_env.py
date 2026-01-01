import os
from pathlib import Path

# Configuration
DOCKER_DIR = Path("docker")
DOCKERFILE_PATH = DOCKER_DIR / "Dockerfile.training"
REQUIREMENTS_PATH = DOCKER_DIR / "requirements.txt"

# Dockerfile Content
DOCKERFILE_CONTENT = """# path: docker/Dockerfile.training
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

# Install PyTorch first (required for Flash Attn)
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
COPY docker/requirements.txt /tmp/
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

# Document mount points
VOLUME ["/home/trainer/data", "/home/trainer/models", "/home/trainer/.cache/huggingface"]

# Default command
CMD ["python3", "-c", "import unsloth; print('Unsloth ready!')"]
"""

# Requirements Content
REQUIREMENTS_CONTENT = """torch==2.2.0
transformers>=4.40.0
datasets>=2.18.0
trl>=0.8.0
peft>=0.10.0
bitsandbytes>=0.43.0
wandb>=0.16.0
accelerate>=0.28.0
sentencepiece
protobuf
"""

def main():
    # Create directory
    DOCKER_DIR.mkdir(exist_ok=True)
    
    # Write Dockerfile
    print(f"Writing {DOCKERFILE_PATH}...")
    with open(DOCKERFILE_PATH, "w") as f:
        f.write(DOCKERFILE_CONTENT)
        
    # Write requirements.txt
    print(f"Writing {REQUIREMENTS_PATH}...")
    with open(REQUIREMENTS_PATH, "w") as f:
        f.write(REQUIREMENTS_CONTENT)
        
    print("\nSetup Complete!")
    print(f"Build command: docker build -t ghostshell-training:latest -f {DOCKERFILE_PATH} .")

if __name__ == "__main__":
    main()
