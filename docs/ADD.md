# Architecture Design Document: Project Pocket Ghostshell

## 1. Overview

**Project:** Local Distillation Pipeline for Kimi k2 → 12B Student Model  
**Version:** 0.1  
**Status:** Draft

### 1.1 Problem Statement

Large-scale MoE models like Kimi k2 Thinking (1T+ parameters) deliver exceptional reasoning capabilities but require >300GB RAM, making them impractical for consumer hardware. This project enables local, API-free inference of comparable reasoning quality on an NVIDIA RTX 5090 (32GB VRAM).

### 1.2 Solution Summary

A three-phase distillation pipeline that:
1. Validates the software stack on cost-effective L4 cloud infrastructure
2. Executes full distillation on H100 with the real Kimi k2 teacher
3. Deploys a quantized 12B model on local RTX 5090 with 65k context

---

## 2. System Architecture

```mermaid
flowchart TB
    subgraph Phase1["Phase 1: Dev (L4-90)"]
        PT[Proxy Teacher<br/>Qwen-32B / DeepSeek-R1]
        TS1[Training Script<br/>train_distill.py]
        SM1[Student Model<br/>12B Base]
        PT --> TS1
        TS1 --> SM1
    end

    subgraph Phase2["Phase 2: Prod (H100-380)"]
        KT[Kimi k2 Teacher<br/>1T+ MoE]
        TL[Teacher Loader<br/>llama.cpp + CPU Offload]
        TS2[Distillation Engine<br/>Unsloth]
        SM2[Student Model<br/>LoRA Fine-tune]
        KT --> TL
        TL --> TS2
        TS2 --> SM2
    end

    subgraph Phase3["Phase 3: Deploy (RTX 5090)"]
        QM[Quantized Model<br/>EXL2 4-6bpw]
        EX[ExLlamaV3<br/>Inference Engine]
        UI[User Interface<br/>TabbyAPI / WebUI]
        SM2 --> QM
        QM --> EX
        EX --> UI
    end

    Phase1 --> Phase2
    Phase2 --> Phase3
```

---

## 3. Component Architecture

### 3.1 Teacher Loading Subsystem

| Component | Technology | Purpose |
|-----------|------------|---------|
| **MoE Loader** | llama.cpp / vLLM | Load Kimi k2 with CPU offloading |
| **Offload Manager** | Custom | Allocate ~80GB VRAM + ~250GB System RAM |
| **CoT Extractor** | Python | Capture hidden "Thinking" traces |

### 3.2 Distillation Engine

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Trainer** | Unsloth | 2x faster training, 70% less VRAM |
| **Loss Function** | KL Divergence | Align student logits with teacher CoT |
| **Context Handler** | Flash Attention 2 | Enable 65k sequence length |
| **Memory Optimizer** | Gradient Checkpointing | Prevent OOM on 12B model |

### 3.3 Inference Engine

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Model Loader** | ExLlamaV3 | Native EXL2 quantization support |
| **KV Cache** | Q4/Q8 Quantized | Fit 65k context in 32GB VRAM |
| **API Server** | TabbyAPI | OpenAI-compatible endpoint |

---

## 4. Data Flow

```mermaid
sequenceDiagram
    participant P as Prompt Dataset
    participant T as Teacher (Kimi k2)
    participant E as CoT Extractor
    participant D as Distillation Engine
    participant S as Student (12B)
    participant Q as Quantizer

    P->>T: Complex reasoning prompt
    T->>E: Full thinking trace + answer
    E->>D: Structured CoT pairs
    D->>S: Train on (prompt, CoT, answer)
    S->>Q: Export to EXL2 format
```

---

## 5. Infrastructure Requirements

### 5.1 Phase-by-Phase Resources

| Phase | Instance | VRAM | System RAM | Cost/hr | Purpose |
|-------|----------|------|------------|---------|---------|
| **Dev** | L4-90 | 24GB | 90GB | SGD 1.12 | Stack validation |
| **Prod** | H100-380 | 80GB | 380GB | SGD 4.08 | Full distillation |
| **Deploy** | RTX 5090 | 32GB | 64GB+ | Local | Inference |

### 5.2 Memory Budget (RTX 5090)

| Component | Memory | Notes |
|-----------|--------|-------|
| Model Weights (12B @ 4bpw) | ~7.5 GB | EXL2 quantization |
| KV Cache (65k context) | ~18 GB | Q4/Q8 cache required |
| CUDA Overhead | ~2 GB | Runtime buffers |
| **Total** | **~27.5 GB** | Fits in 32GB |

---

## 6. Key Design Decisions

### 6.1 Why CPU Offloading for Teacher?

> [!IMPORTANT]
> Kimi k2's 1T+ parameters exceed any single GPU's memory. CPU offloading enables loading inactive MoE experts into system RAM while keeping active experts in VRAM.

**Trade-off:** Slower inference speed vs. feasibility of local generation.

### 6.2 Why EXL2 Quantization?

| Format | Pros | Cons |
|--------|------|------|
| **EXL2** | Best quality-per-bit, ExLlamaV3 native | Limited to NVIDIA GPUs |
| GGUF | Cross-platform | Slightly lower quality |
| AWQ | Fast | Higher memory footprint |

**Decision:** EXL2 for optimal RTX 5090 performance.

### 6.3 Why Unsloth for Training?

- **2x speed improvement** over standard HuggingFace training
- **70% VRAM reduction** via kernel fusion
- Native support for 65k context with RoPE scaling

---

## 7. Failure Modes & Mitigations

| Failure Mode | Impact | Mitigation |
|--------------|--------|------------|
| OOM during 65k training | Training crash | Gradient checkpointing + reduced batch size |
| Teacher CoT not captured | Student learns answers only | Explicit thinking token extraction |
| Quantization quality loss | Degraded reasoning | Test 4/5/6 bpw and select optimal |
| KV cache overflow | Inference crash | Enforce Q4 cache + chunked pre-fill |

---

## 8. Security & Privacy Considerations

- **No API dependencies:** All data stays local during inference
- **Training data control:** Full ownership of distillation dataset
- **Air-gapped option:** Trained model works completely offline

---

## 9. Open Questions

1. **Base Model Selection:** Mistral-Nemo 12B (better context) vs Qwen 2.5 14B (stronger base)?
2. **CoT Format:** How to structure extracted thinking traces for training?
3. **Evaluation Metrics:** How to measure reasoning capability parity with teacher?

---

## 10. References

- [PRD.md](file:///home/kasm-user/workspace/dspy/ghostshell/docs/PRD.md) - Product Requirements
- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [ExLlamaV3 Repository](https://github.com/turboderp/exllamav3)
