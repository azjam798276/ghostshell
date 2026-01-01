# PRD: Project "Pocket Ghostshell" – Local Distillation Pipeline

## 1. Executive Summary

The goal is to distill the reasoning capabilities of the **Kimi k2 Thinking** (1T+ MoE) model into a compact **12B Student Model** optimized for the **NVIDIA RTX 5090**. This project bypasses API dependencies by running the teacher model locally on cloud infrastructure for data generation, ensuring data privacy and unlimited "Thinking" iterations.

**End State:** A 12B parameter model running locally on an RTX 5090 using **ExLlamaV3**, capable of **65k context length** with deep reasoning capabilities comparable to the teacher.

---

## 2. Technical Context & Constraints

### 2.1 The Challenge

* **Teacher:** Kimi k2 Thinking (Massive MoE). Requires >300GB RAM to load even with quantization.
* **Student:** ~12B Parameters (e.g., Mistral-Nemo or Qwen-2.5-14B based).
* **Target Inference Hardware:** NVIDIA RTX 5090 (Consumer Flagship).
* **Key Constraint:** High Context (65k) + Chain of Thought (CoT) preservation.

### 2.2 Hardware Strategy

* **Phase 1 (Dev):** `L4-90` (Cloud) – For pipeline architecture and debugging.
* **Phase 2 (Prod):** `H100-380` (Cloud) – For heavy lifting, loading the Teacher, and Distillation.
* **Phase 3 (Deployment):** Local RTX 5090 – For end-user inference.

---

## 3. Phase 1: Architecture & Development (Dev Environment)

**Objective:** Validate the software stack and distillation scripts without incurring high H100 costs.
**Infrastructure:** `L4-90` (Ada Lovelace, 90GB System RAM, SGD 1.12/hr).

### Requirements:

1. **Environment Setup:**
* Deploy **Unsloth** for efficient BF16 training.
* Set up **ExLlamaV3** loader to verify student compatibility.
* Configure `llama.cpp` or custom MoE loader with **CPU Offloading** enabled (crucial for Phase 2).


2. **Proxy Teacher Pipeline:**
* Since Kimi k2 cannot fit in L4-90 RAM, use a **Proxy Teacher** (e.g., Qwen-2.5-32B-Instruct or DeepSeek-R1-Distill) to simulate the teacher's input/output.


3. **Context Window Stress Test:**
* Simulate 65k context handling on the student model.
* Verify **Flash Attention 2** and **Gradient Checkpointing** are active to prevent OOM on the 12B model during training.


4. **Deliverable:** Validated `train_distill.py` script that handles the Teacher-Student interaction loop.

---

## 4. Phase 2: Execution & Distillation (Production Environment)

**Objective:** Load the real Kimi k2 Teacher, generate high-quality "Thinking" traces (CoT), and train the student.
**Infrastructure:** `H100-380` (Hopper, 380GB System RAM, SGD 4.08/hr).

### Requirements:

1. **Teacher Loading (The "Heavy Lift"):**
* Load **Kimi k2 Thinking** using aggressive CPU offloading.
* **RAM Strategy:** Allocate ~80GB (VRAM) for active experts/context and ~250GB+ (System RAM) for idle experts.


2. **Distillation Process:**
* **Input:** Complex prompts requiring deep reasoning.
* **Teacher Output:** Capture the full "Thinking" process (hidden CoT) + Final Answer.
* **Student Training:** Fine-tune the 12B model to mimic the *reasoning steps*, not just the answer.


3. **Optimization:**
* Use **Unsloth** to maximize training throughput (2x faster, 70% less VRAM).
* Batch size tuning to balance Teacher generation speed vs. Student training speed.



---

## 5. Phase 3: Deployment Target (RTX 5090)

**Objective:** Ensure the distilled model runs efficiently on consumer hardware.

### 5.1 Student Model Specs

* **Base Architecture:** 12B Parameters (Mistral-Nemo / Llama-3-based).
* **Format:** EXL2 (ExLlamaV3) Quantization.
* **Weights:** 4.0bpw to 6.0bpw (Bits Per Weight).
* **Context:** 65,000 tokens.



### 5.2 Memory Budget (RTX 5090 Estimated ~32GB VRAM)

To fit 65k context on a single card, strict memory management is required:

| Component | Est. Memory Usage | Notes |
| --- | --- | --- |
| **Model Weights (12B @ 4.0bpw)** | ~7.5 GB | High quality EXL2 quantization. |
| **KV Cache (65k Context)** | ~18 GB | **Critical:** Must use **Q4/Q8 Cache** feature in ExLlamaV3. Standard FP16 cache for 65k would overflow (>40GB). |
| **CUDA Overhead** | ~1-2 GB |  |
| **Total** | **~27.5 GB** | **Fits safely within 32GB.** |

---

## 6. Software Stack Definition

### 6.1 Teacher Loader (Phase 2)

* **Engine:** `llama.cpp` (server mode) or `vLLM` (if CPU swap is supported for MoE).
* **Settings:**
* `--n-gpu-layers`: Maximize to fill H100 80GB VRAM.
* `--main-gpu`: 0.
* `--ctx-size`: >8192 (Teacher doesn't need 65k, only Student needs to learn to handle it).



### 6.2 Student Trainer (Unsloth)

* **Config:**
* `load_in_4bit = True`
* `max_seq_length = 65536` (RoPE Scaling required).
* `r = 64`, `lora_alpha = 16`.
* **Loss Function:** Specialized Distillation Loss (KL Divergence) to align student logits with teacher "thinking" tokens.



### 6.3 Inference Engine (ExLlamaV3)

* **Loader:** ExLlamaV3 (native python or via TabbyAPI/Text-Gen-WebUI).
* **Cache:** `cache_8bit` or `cache_4bit` enabled.
* **Chunking:** Input prompt processing chunked to avoid OOM during pre-fill.

---

## 7. Next Steps (Immediate Action Items)

1. **Select Base Model:** Confirm if the 12B student will be based on **Mistral-Nemo 12B** (excellent context handling) or **Qwen 2.5 14B** (quantized down).
2. **Generate Test Script:** Create the `test_distillation.py` for Phase 1 (L4-90).

**Would you like me to generate the Phase 1 `test_distillation.py` script now, or discuss the choice of the 12B base model first?**
