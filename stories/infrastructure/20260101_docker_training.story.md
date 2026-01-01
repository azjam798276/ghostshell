---
id: "20260101_docker_training"
difficulty: "medium"
tags: ["infrastructure", "docker", "cuda", "training"]
tech_stack: "Docker, NVIDIA Container Toolkit, Python 3.10+"
---

# User Story
As a DevOps engineer, I want a Docker image for training, so I can run distillation jobs on any cloud instance with NVIDIA GPUs.

# Context & Constraints
**Dockerfile Requirements:**
```dockerfile
FROM nvidia/cuda:12.1-devel-ubuntu22.04
# Install Python, PyTorch, Unsloth, etc.
```

**Environment:**
- CUDA 12.1+
- Python 3.10+
- Full Unsloth stack
- Flash Attention 2

**Performance Thresholds:**
| Metric | Threshold |
|--------|-----------|
| Image size | <15GB |
| Build time | <30 minutes |
| GPU detection | Automatic |

# Acceptance Criteria
- [ ] **Base Image:** Use nvidia/cuda with devel variant
- [ ] **Python Setup:** Install Python 3.10 with venv
- [ ] **Dependencies:** Install all training requirements
- [ ] **Flash Attention:** Build FA2 from source
- [ ] **Volume Mounts:** Document data/model mount points
- [ ] **GPU Access:** Verify nvidia-smi works in container
- [ ] **Non-root:** Run as non-root user
