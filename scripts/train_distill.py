import yaml
import sys
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Any, Dict, List

from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments


@dataclass
class TrainingResult:
    final_loss: float
    checkpoint_path: str
    total_steps: int


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def train_distillation(
    cot_data_path: str,
    config_path: str,
    output_dir: str,
    resume_from: Optional[str] = None
) -> TrainingResult:
    """Train student model on CoT data using Unsloth.
    
    Returns:
        TrainingResult with loss curves and checkpoints
    """
    
    config = load_config(Path(config_path))
    model_cfg = config['model']
    lora_cfg = config['lora']
    train_cfg = config['training']
    
    # 1. Load model with Unsloth (4-bit quantization, RoPE scaling handled automatically)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg['base'],
        max_seq_length=model_cfg['max_seq_length'],
        load_in_4bit=model_cfg['load_in_4bit'],
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    
    # 2. Apply LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg['r'],
        lora_alpha=lora_cfg['lora_alpha'],
        target_modules=lora_cfg['target_modules'],
        lora_dropout=lora_cfg.get('lora_dropout', 0.0),
        use_gradient_checkpointing="unsloth",  # Enable efficient gradient checkpointing
        random_state=3407,
    )
    
    # 3. Load and format dataset
    dataset = Dataset.from_json(cot_data_path)
    
    # Ensure dataset has a 'text' field for SFTTrainer
    if "text" not in dataset.column_names:
        def format_prompt(example):
            # Construct a prompt that encourages reasoning
            # Adjust this template based on specific base model requirements if needed
            prompt = example.get('prompt', '')
            thinking = "\n".join(example.get('thinking_steps', []) or [])
            answer = example.get('final_answer', '')
            
            # Simple format: User -> <think>... -> Answer
            text = f"User: {prompt}\n\nAssistant: <think>\n{thinking}\n</think>\n\n{answer}"
            return {"text": text}
            
        dataset = dataset.map(format_prompt)

    # 4. Configure Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_cfg.get('batch_size', 2),
        gradient_accumulation_steps=train_cfg.get('gradient_accumulation_steps', 4),
        learning_rate=float(train_cfg.get('learning_rate', 2e-4)),
        warmup_ratio=train_cfg.get('warmup_ratio', 0.05),
        num_train_epochs=train_cfg.get('num_epochs', 1),
        logging_steps=10,
        save_steps=train_cfg.get('save_steps', 500),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",  # Memory efficient optimizer
        report_to="wandb",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
    )
    
    # 5. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=model_cfg['max_seq_length'],
        args=training_args,
    )
    
    # 6. Train
    print(f"Starting training with context length: {model_cfg['max_seq_length']}")
    trainer_stats = trainer.train(resume_from_checkpoint=resume_from)
    
    # 7. Save Artifacts
    final_path = Path(output_dir) / "final"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    
    # 8. Return Metrics
    return TrainingResult(
        final_loss=trainer_stats.training_loss,
        checkpoint_path=str(final_path),
        total_steps=trainer.state.global_step
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python train_distill.py <cot_data_path> <config_path> <output_dir> [resume_from]")
        sys.exit(1)
        
    result = train_distillation(
        cot_data_path=sys.argv[1],
        config_path=sys.argv[2],
        output_dir=sys.argv[3],
        resume_from=sys.argv[4] if len(sys.argv) > 4 else None
    )
    print(f"Training complete: {result}")
