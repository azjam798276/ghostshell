---
id: "20260101_exl2_quantization"
difficulty: "medium"
tags: ["inference", "quantization", "exl2", "exllamav3"]
tech_stack: "Python 3.10+, ExLlamaV3, CUDA 12.1+"
---

# User Story
As a quantization engineer, I want to convert the trained model to EXL2 format, so it can run efficiently on RTX 5090 with 65k context.

# Context & Constraints
**Interface Requirements:**
```python
def quantize_to_exl2(
    model_path: str,
    output_path: str,
    bits: float = 4.5,
    head_bits: float = 6.0,
    calibration_data: str | None = None
) -> QuantizationResult:
    """
    Quantize model to EXL2 format.
    
    Returns:
        QuantizationResult with output paths and quality metrics
    """
```

**Quantization Options:**
| Setting | Options | Memory Impact |
|---------|---------|---------------|
| bits | 4.0 / 4.5 / 5.0 / 6.0 | ~7.5 / ~8.5 / ~9.5 / ~11 GB |
| head_bits | 6.0 / 8.0 | Attention quality |
| calibration_samples | 64 / 128 / 256 | Accuracy |

**Performance Thresholds:**
| Metric | Threshold |
|--------|-----------|
| Perplexity increase | <5% vs full precision |
| VRAM usage | <12GB for weights |
| Quantization time | <2 hours |

# Acceptance Criteria
- [ ] **Load Model:** Load full-precision or BF16 model
- [ ] **Calibration:** Run calibration on representative data
- [ ] **Quantize Weights:** Convert to specified bpw
- [ ] **Preserve Heads:** Use higher precision for attention heads
- [ ] **Output EXL2:** Write compatible EXL2 format
- [ ] **Validate:** Compute perplexity on validation set
- [ ] **Memory Report:** Report expected VRAM usage
