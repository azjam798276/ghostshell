---
id: "unsloth_grpo_training_golden"
source_url: "https://github.com/sdiehl/tiny-r1/blob/main/train_unsloth.py"
source_repo: "sdiehl/tiny-r1"
tags: ["training", "unsloth", "lora", "grpo", "4-bit", "vllm"]
---

## Problem
Train a reasoning model using Unsloth with 4-bit quantization and GRPO (Group Relative Policy Optimization).
- Load base model with 4-bit BitsAndBytes
- Apply LoRA to all attention + MLP modules
- Use gradient checkpointing for memory efficiency
- Export to multiple formats (LoRA, merged, GGUF)

## Solution
```python
# path: scripts/train_grpo.py
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel, PatchFastRL, is_bfloat16_supported

max_seq_length = 512
lora_rank = 32

# Load model with 4-bit quantization
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="meta-llama/meta-Llama-3.1-8B-Instruct",
    max_seq_length=max_seq_length,
    load_in_4bit=True,  # 4-bit quantization
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=0.6,
)

# Apply LoRA with gradient checkpointing
model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=lora_rank,
    use_gradient_checkpointing="unsloth",  # Memory-efficient
    random_state=1337,
)

# Training configuration
training_args = GRPOConfig(
    use_vllm=True,  # Fast inference backend
    learning_rate=5e-6,
    adam_beta1=0.9,
    adam_beta2=0.99,
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
    bf16=is_bfloat16_supported(),
    gradient_accumulation_steps=1,
    per_device_train_batch_size=1,
    max_grad_norm=0.1,
    save_steps=250,
    output_dir="outputs",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=reward_funcs,  # Multiple reward functions
    args=training_args,
    train_dataset=dataset,
)
trainer.train()

# Save in multiple formats
model.save_lora("grpo_saved_lora")
model.save_pretrained_merged("model", tokenizer, save_method="merged_16bit")
model.save_pretrained_gguf("model", tokenizer, quantization_method="q4_k_m")
```

## Key Techniques
- **4-bit BitsAndBytes**: `load_in_4bit=True` reduces VRAM by 4x
- **Gradient checkpointing**: `use_gradient_checkpointing="unsloth"` recomputes activations
- **Paged AdamW 8-bit**: Stores optimizer states in CPU RAM overflow
- **vLLM integration**: `use_vllm=True` accelerates RL generation
- **Multi-format export**: LoRA, merged 16-bit, GGUF q4_k_m for deployment flexibility
