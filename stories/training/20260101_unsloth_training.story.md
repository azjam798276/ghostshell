---
id: "20260101_unsloth_training"
difficulty: "hard"
tags: ["training", "unsloth", "lora", "distillation"]
tech_stack: "Python 3.10+, Unsloth, PyTorch, Transformers"
---

# User Story
As an ML engineer, I want to train the student model using Unsloth, so I can achieve 2x training speed with 70% less VRAM.

# Context & Constraints
**Interface Requirements:**
```python
def train_distillation(
    cot_data_path: str,
    config_path: str,
    output_dir: str,
    resume_from: str | None = None
) -> TrainingResult:
    """
    Train student model on CoT data using Unsloth.
    
    Returns:
        TrainingResult with loss curves and checkpoints
    """
```

**Configuration:**
```yaml
model:
  base: "mistralai/Mistral-Nemo-Base-2407"
  load_in_4bit: true
  max_seq_length: 65536

lora:
  r: 64
  lora_alpha: 16
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
```

**Performance Thresholds:**
| Metric | Threshold |
|--------|-----------|
| Training speed | >2x vs HuggingFace |
| VRAM usage | <22GB on L4-90 |
| Loss convergence | <1.0 after 3 epochs |

# Acceptance Criteria
- [ ] **Model Loading:** Load base model with 4-bit quantization
- [ ] **LoRA Config:** Apply LoRA to attention modules
- [ ] **65k Context:** Enable RoPE scaling for long sequences
- [ ] **Gradient Checkpointing:** Reduce memory for long sequences
- [ ] **Flash Attention:** Use FA2 for efficient attention
- [ ] **Checkpointing:** Save checkpoints every N steps
- [ ] **Resume:** Support resuming from checkpoint
- [ ] **Metrics:** Log loss to WandB
