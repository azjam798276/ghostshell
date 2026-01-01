# Technical Design Document: Project Pocket Ghostshell

## 1. Overview

**Project:** Local Distillation Pipeline  
**Version:** 0.1  
**Status:** Draft

This document specifies the technical implementation details for each component of the Pocket Ghostshell distillation pipeline.

---

## 2. Directory Structure

```
ghostshell/
├── docs/
│   ├── PRD.md              # Product requirements
│   ├── ADD.md              # Architecture design
│   └── TDD.md              # Technical design (this file)
├── scripts/
│   ├── train_distill.py    # Main distillation training script
│   ├── test_distillation.py # Phase 1 validation script
│   ├── extract_cot.py      # CoT extraction from teacher
│   └── quantize_exl2.py    # EXL2 quantization wrapper
├── configs/
│   ├── teacher_loader.yaml # Kimi k2 loading configuration
│   ├── student_train.yaml  # Unsloth training config
│   └── inference.yaml      # ExLlamaV3 inference settings
├── data/
│   ├── prompts/            # Input reasoning prompts
│   └── cot_pairs/          # Extracted (prompt, cot, answer) tuples
└── models/
    ├── base/               # Base 12B model weights
    ├── lora/               # LoRA adapters after training
    └── quantized/          # Final EXL2 quantized models
```

---

## 3. Component Specifications

### 3.1 Teacher Loader (`scripts/teacher_loader.py`)

**Purpose:** Load Kimi k2 with aggressive CPU offloading on H100-380.

#### Configuration Schema

```yaml
# configs/teacher_loader.yaml
model:
  path: "/models/kimi-k2-thinking"
  format: "safetensors"

offload:
  strategy: "layer_wise"
  gpu_layers: 40           # Layers kept in 80GB VRAM
  cpu_layers: -1           # Remaining to 250GB+ RAM
  
context:
  max_length: 8192         # Teacher context (student learns 65k)
  batch_size: 1            # Memory-constrained

server:
  host: "127.0.0.1"
  port: 8080
  api_format: "openai"
```

#### Interface

```python
class TeacherLoader:
    def __init__(self, config_path: str):
        """Initialize teacher model with CPU offloading."""
        
    def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        extract_thinking: bool = True
    ) -> TeacherOutput:
        """Generate response with optional CoT extraction."""
        
    def get_memory_usage(self) -> MemoryStats:
        """Return current VRAM/RAM allocation."""

@dataclass
class TeacherOutput:
    thinking: str           # Hidden CoT trace
    answer: str             # Final response
    tokens_generated: int
    generation_time_ms: float
```

---

### 3.2 CoT Extractor (`scripts/extract_cot.py`)

**Purpose:** Parse teacher outputs into structured training pairs.

#### Data Schema

```python
@dataclass
class CoTSample:
    prompt: str             # Original input
    thinking_steps: list[str]  # Decomposed reasoning
    final_answer: str
    metadata: dict          # Token counts, difficulty score
```

#### Output Format (JSONL)

```json
{
  "prompt": "Solve: If x + 2 = 5, what is x?",
  "thinking": [
    "Step 1: I need to isolate x",
    "Step 2: Subtract 2 from both sides",
    "Step 3: x = 5 - 2 = 3"
  ],
  "answer": "x = 3",
  "tokens": {"prompt": 12, "thinking": 45, "answer": 5}
}
```

---

### 3.3 Distillation Trainer (`scripts/train_distill.py`)

**Purpose:** Fine-tune 12B student to replicate teacher reasoning.

#### Training Configuration

```yaml
# configs/student_train.yaml
model:
  base: "mistralai/Mistral-Nemo-Base-2407"  # or Qwen/Qwen2.5-14B
  load_in_4bit: true
  max_seq_length: 65536

lora:
  r: 64
  lora_alpha: 16
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
  lora_dropout: 0.0

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 2e-4
  warmup_ratio: 0.03
  num_epochs: 3
  
  # Memory optimization
  gradient_checkpointing: true
  flash_attention: true
  
loss:
  type: "kl_divergence"
  temperature: 2.0
  alpha: 0.5  # Balance KL vs CE loss
```

#### Training Script Interface

```python
def train_distillation(
    cot_data_path: str,
    config_path: str,
    output_dir: str,
    resume_from: str | None = None
) -> TrainingResult:
    """
    Main distillation training entry point.
    
    Args:
        cot_data_path: Path to JSONL CoT pairs
        config_path: YAML training configuration
        output_dir: Directory for checkpoints and logs
        resume_from: Optional checkpoint to resume from
        
    Returns:
        TrainingResult with loss curves and final metrics
    """
```

---

### 3.4 Quantizer (`scripts/quantize_exl2.py`)

**Purpose:** Convert trained model to EXL2 format for RTX 5090.

#### Quantization Options

| Setting | Value | Memory Impact |
|---------|-------|---------------|
| **Bits Per Weight** | 4.0 / 5.0 / 6.0 | ~7.5GB / ~9GB / ~11GB |
| **Head Bits** | 6.0 | Preserve attention quality |
| **Calibration Samples** | 128 | Balance speed vs accuracy |

#### Interface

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
    
    Args:
        model_path: Path to full-precision model
        output_path: Output directory for EXL2 files
        bits: Target bits per weight
        head_bits: Bits for attention heads
        calibration_data: Path to calibration samples
    """
```

---

### 3.5 Inference Server (`scripts/serve.py`)

**Purpose:** Serve quantized model via OpenAI-compatible API.

#### Configuration

```yaml
# configs/inference.yaml
model:
  path: "/models/quantized/ghostshell-12b-exl2-4.5bpw"
  
cache:
  mode: "Q4"              # Q4 or Q8 KV cache
  max_seq_len: 65536
  
chunking:
  chunk_size: 2048        # Pre-fill chunk size
  
server:
  host: "0.0.0.0"
  port: 5000
  max_concurrent: 4
```

#### Memory Validation

```python
def validate_memory_budget(config_path: str) -> MemoryReport:
    """
    Pre-flight check for RTX 5090 memory constraints.
    
    Returns MemoryReport with:
    - model_weight_mb: Quantized weight size
    - kv_cache_mb: Expected cache at max context
    - overhead_mb: CUDA buffers
    - total_mb: Sum (must be < 32000)
    - fits: bool
    """
```

---

## 4. Development Phases

### 4.1 Phase 1: Stack Validation (L4-90)

#### Test Script: `test_distillation.py`

```python
def phase1_validation():
    """
    Validate entire pipeline with proxy teacher.
    
    Steps:
    1. Load proxy teacher (Qwen-32B-Instruct)
    2. Generate 100 CoT samples
    3. Train student for 10 steps
    4. Verify gradient flow and memory usage
    5. Test 65k context window handling
    """
    
    # Expected outputs:
    # - No OOM errors
    # - Loss decreasing trend
    # - Memory peak < 22GB VRAM
```

#### Exit Criteria

- [ ] Proxy teacher loads and generates
- [ ] CoT extraction produces valid JSONL
- [ ] Student training completes 10 steps without OOM
- [ ] 65k context test passes

---

### 4.2 Phase 2: Full Distillation (H100-380)

#### Execution Plan

```bash
# 1. Load teacher (expect ~5 min cold start)
python scripts/teacher_loader.py --config configs/teacher_loader.yaml

# 2. Generate CoT dataset (~10k samples)
python scripts/extract_cot.py \
  --prompts data/prompts/reasoning_v1.jsonl \
  --output data/cot_pairs/kimi_cot_10k.jsonl \
  --teacher-url http://127.0.0.1:8080

# 3. Train student
python scripts/train_distill.py \
  --data data/cot_pairs/kimi_cot_10k.jsonl \
  --config configs/student_train.yaml \
  --output models/lora/ghostshell-v1
```

#### Exit Criteria

- [ ] 10k+ CoT samples generated
- [ ] Training loss < 1.0
- [ ] Evaluation perplexity acceptable

---

### 4.3 Phase 3: Deployment (RTX 5090)

#### Quantization & Validation

```bash
# 1. Merge LoRA weights
python scripts/merge_lora.py \
  --base models/base/mistral-nemo-12b \
  --lora models/lora/ghostshell-v1 \
  --output models/merged/ghostshell-full

# 2. Quantize to EXL2
python scripts/quantize_exl2.py \
  --model models/merged/ghostshell-full \
  --output models/quantized/ghostshell-4.5bpw \
  --bits 4.5

# 3. Validate memory budget
python scripts/serve.py --validate-only --config configs/inference.yaml

# 4. Start server
python scripts/serve.py --config configs/inference.yaml
```

---

## 5. API Specifications

### 5.1 Inference Endpoint

```
POST /v1/chat/completions
```

#### Request

```json
{
  "model": "ghostshell-12b",
  "messages": [
    {"role": "user", "content": "Explain quantum entanglement step by step"}
  ],
  "max_tokens": 4096,
  "temperature": 0.7,
  "stream": true
}
```

#### Response (Streaming)

```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion.chunk",
  "choices": [{
    "delta": {"content": "Let me think through this..."},
    "index": 0
  }]
}
```

---

## 6. Testing Strategy

### 6.1 Unit Tests

| Test | Purpose | Command |
|------|---------|---------|
| `test_cot_parser.py` | Validate CoT extraction | `pytest tests/test_cot_parser.py` |
| `test_memory_budget.py` | Verify memory calculations | `pytest tests/test_memory_budget.py` |
| `test_quantization.py` | EXL2 output validation | `pytest tests/test_quantization.py` |

### 6.2 Integration Tests

| Test | Purpose | Command |
|------|---------|---------|
| `test_e2e_training.py` | Full training loop (10 steps) | `pytest tests/test_e2e_training.py -v` |
| `test_inference.py` | API endpoint validation | `pytest tests/test_inference.py` |

### 6.3 Benchmark Tests

| Metric | Target | Test |
|--------|--------|------|
| Inference speed | >30 tok/s @ 65k ctx | `scripts/benchmark.py --context 65000` |
| Memory peak | <30GB | `scripts/benchmark.py --measure-memory` |
| Reasoning parity | >85% teacher match | `scripts/eval_reasoning.py` |

---

## 7. Dependencies

### 7.1 Python Packages

```
# requirements.txt
torch>=2.1.0
unsloth>=2024.1
transformers>=4.40.0
exllamav3>=0.1.0
flash-attn>=2.5.0
datasets>=2.18.0
pyyaml>=6.0
fastapi>=0.110.0
uvicorn>=0.29.0
```

### 7.2 System Requirements

| Component | Phase 1 (L4) | Phase 2 (H100) | Phase 3 (5090) |
|-----------|--------------|----------------|----------------|
| CUDA | 12.1+ | 12.1+ | 12.1+ |
| Driver | 535+ | 535+ | 560+ (Blackwell) |
| Python | 3.10+ | 3.10+ | 3.10+ |

---

## 8. Monitoring & Logging

### 8.1 Training Metrics (WandB)

- `train/loss` - KL divergence loss
- `train/learning_rate` - LR schedule
- `memory/vram_peak_gb` - Peak VRAM usage
- `memory/ram_peak_gb` - Peak system RAM

### 8.2 Inference Metrics (Prometheus)

- `ghostshell_tokens_per_second` - Generation speed
- `ghostshell_context_length` - Current context size
- `ghostshell_memory_used_bytes` - VRAM utilization
- `ghostshell_request_latency_ms` - E2E latency

---

## 9. References

- [PRD.md](file:///home/kasm-user/workspace/dspy/ghostshell/docs/PRD.md) - Product Requirements
- [ADD.md](file:///home/kasm-user/workspace/dspy/ghostshell/docs/ADD.md) - Architecture Design
