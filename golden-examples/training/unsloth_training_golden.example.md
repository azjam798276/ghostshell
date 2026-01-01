---
id: "unsloth_training_golden"
source_story: "ghostshell/stories/training/20260101_unsloth_training.story.md"
tags: ["training", "unsloth", "lora", "distillation", "python"]
---

## Problem
Train student model using Unsloth for fast, memory-efficient distillation.
- Load base model with 4-bit quantization
- Apply LoRA to attention modules
- Enable 65k context with RoPE scaling
- Log metrics to WandB

## Solution
```python
# path: scripts/train_distill.py
import yaml
from pathlib import Path
from dataclasses import dataclass

import torch
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments


@dataclass
class TrainingResult:
    final_loss: float
    checkpoint_path: str
    total_steps: int


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def train_distillation(
    cot_data_path: str,
    config_path: str,
    output_dir: str,
    resume_from: str | None = None
) -> TrainingResult:
    """Train student model on CoT data."""
    
    config = load_config(Path(config_path))
    model_cfg = config['model']
    lora_cfg = config['lora']
    train_cfg = config['training']
    
    # Load model with Unsloth
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg['base'],
        max_seq_length=model_cfg['max_seq_length'],
        load_in_4bit=model_cfg['load_in_4bit'],
        dtype=torch.bfloat16
    )
    
    # Apply LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg['r'],
        lora_alpha=lora_cfg['lora_alpha'],
        target_modules=lora_cfg['target_modules'],
        lora_dropout=lora_cfg.get('lora_dropout', 0.0),
        use_gradient_checkpointing="unsloth"
    )
    
    # Load dataset
    dataset = Dataset.from_json(cot_data_path)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_cfg['batch_size'],
        gradient_accumulation_steps=train_cfg['gradient_accumulation_steps'],
        learning_rate=train_cfg['learning_rate'],
        warmup_ratio=train_cfg['warmup_ratio'],
        num_train_epochs=train_cfg['num_epochs'],
        logging_steps=10,
        save_steps=500,
        bf16=True,
        optim="adamw_8bit",
        report_to="wandb"
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=model_cfg['max_seq_length'],
        args=training_args
    )
    
    # Train
    if resume_from:
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()
    
    # Save final model
    final_path = Path(output_dir) / "final"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    
    return TrainingResult(
        final_loss=trainer.state.log_history[-1].get('loss', 0),
        checkpoint_path=str(final_path),
        total_steps=trainer.state.global_step
    )


if __name__ == "__main__":
    import sys
    result = train_distillation(
        cot_data_path=sys.argv[1],
        config_path=sys.argv[2],
        output_dir=sys.argv[3]
    )
    print(f"Training complete: {result}")
```

## Key Techniques
- FastLanguageModel for 2x training speed
- 4-bit quantization to reduce VRAM
- LoRA targeting all attention projections
- Gradient checkpointing with "unsloth" mode
- AdamW 8-bit optimizer for memory efficiency
- BF16 training for numerical stability
