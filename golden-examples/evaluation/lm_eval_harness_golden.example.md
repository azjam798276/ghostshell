---
id: "lm_eval_harness_golden"
source_url: "https://github.com/EleutherAI/lm-evaluation-harness"
source_repo: "EleutherAI/lm-evaluation-harness"
repo_stars: 11000
tags: ["evaluation", "benchmark", "mmlu", "gsm8k", "perplexity"]
---

## Problem
Evaluate model quality on standard benchmarks and compare quantized vs full-precision.
- Run MMLU, GSM8K, HumanEval benchmarks
- Measure perplexity and accuracy
- Compare quantization quality degradation
- Generate detailed reports

## Solution
```python
# path: scripts/eval_benchmark.py
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from typing import Dict, List
import json
from pathlib import Path


def evaluate_model(
    model_path: str,
    tasks_list: List[str] = ["mmlu", "gsm8k", "hellaswag"],
    num_fewshot: int = 5,
    batch_size: int = 8,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Evaluate model on multiple benchmarks.
    
    Args:
        model_path: Path to model or HF hub name
        tasks_list: List of task names
        num_fewshot: Number of few-shot examples
        batch_size: Batch size for evaluation
        device: Device to run on
        
    Returns:
        Dict of task: score pairs
    """
    # Load model
    lm = HFLM(
        pretrained=model_path,
        device=device,
        batch_size=batch_size,
        trust_remote_code=True,
    )
    
    # Run evaluation
    results = evaluator.simple_evaluate(
        model=lm,
        tasks=tasks_list,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        log_samples=True,
        write_out=True,
    )
    
    # Extract scores
    scores = {}
    for task in tasks_list:
        if task in results["results"]:
            task_results = results["results"][task]
            # Get primary metric (accuracy, exact_match, etc)
            for key, value in task_results.items():
                if "acc" in key or "exact_match" in key:
                    scores[task] = value
                    break
    
    return scores


def compare_models(
    base_model: str,
    quantized_model: str,
    tasks_list: List[str] = ["mmlu", "gsm8k"],
) -> Dict[str, Dict[str, float]]:
    """Compare performance degradation from quantization."""
    
    print("Evaluating base model...")
    base_scores = evaluate_model(base_model, tasks_list)
    
    print("Evaluating quantized model...")
    quant_scores = evaluate_model(quantized_model, tasks_list)
    
    # Calculate degradation
    comparison = {}
    for task in tasks_list:
        base_score = base_scores.get(task, 0)
        quant_score = quant_scores.get(task, 0)
        
        if base_score > 0:
            degradation = ((base_score - quant_score) / base_score) * 100
        else:
            degradation = 0
        
        comparison[task] = {
            "base": base_score,
            "quantized": quant_score,
            "degradation_pct": degradation,
        }
    
    return comparison


def measure_perplexity(
    model_path: str,
    eval_data: str = "wikitext",
    max_samples: int = 1000,
) -> float:
    """Measure perplexity on evaluation dataset."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map="auto",
        torch_dtype=torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    
    total_loss = 0
    total_tokens = 0
    
    for i, sample in enumerate(dataset):
        if i >= max_samples:
            break
        
        text = sample["text"]
        if not text.strip():
            continue
            
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
            total_tokens += inputs["input_ids"].size(1)
    
    perplexity = torch.exp(torch.tensor(total_loss / total_tokens)).item()
    return perplexity


if __name__ == "__main__":
    # Compare base vs quantized
    comparison = compare_models(
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        quantized_model="./quantized_model",
        tasks_list=["mmlu", "gsm8k", "hellaswag"],
    )
    
    print("\n=== Benchmark Comparison ===")
    for task, metrics in comparison.items():
        print(f"\n{task}:")
        print(f"  Base: {metrics['base']:.3f}")
        print(f"  Quantized: {metrics['quantized']:.3f}")
        print(f"  Degradation: {metrics['degradation_pct']:.2f}%")
```

## Key Techniques
- **lm-evaluation-harness**: Industry-standard benchmarking framework
- **Few-shot evaluation**: `num_fewshot=5` for in-context learning
- **Sample logging**: `log_samples=True` saves predictions for analysis
- **Perplexity measurement**: Direct loss computation on wikitext
- **Degradation tracking**: Percentage quality loss from quantization
