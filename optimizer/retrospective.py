#!/usr/bin/env python3
"""
Retrospective Generator: Auto-generate Golden Examples from Successful Traces.

Reads trace logs from optimization runs and generates .example.md files
for successful rollouts to use in future fewshot optimization.
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict


def extract_key_techniques(code_patch: str) -> List[str]:
    """Extract key coding patterns from code."""
    techniques = []
    
    patterns = {
        "Gradient checkpointing": r'gradient.?checkpoint|use_reentrant',
        "LoRA/PEFT": r'LoraConfig|peft|lora_r|lora_alpha',
        "4-bit quantization": r'load_in_4bit|BitsAndBytes|bnb_4bit',
        "Flash Attention": r'flash.?attn|FlashAttention',
        "Unsloth optimization": r'FastLanguageModel|unsloth',
        "ExLlamaV2": r'ExLlamaV2|exl2|EXL2',
        "KV cache management": r'cache_8bit|kv_cache|past_key_values',
        "Streaming generation": r'generate_stream|yield.*token',
        "Error handling": r'try.*except|raise.*Error',
        "Type hints": r'def.*\(.*:.*\).*->',
    }
    
    for technique, pattern in patterns.items():
        if re.search(pattern, code_patch, re.IGNORECASE):
            techniques.append(technique)
    
    return techniques[:5]  # Limit to 5


def generate_example_content(
    rollout_id: str,
    story_context: str,
    code_patch: str,
    techniques: List[str],
    tags: List[str],
    score: float
) -> str:
    """Generate .example.md content from trace data."""
    
    # Truncate for readability
    problem = story_context[:1000] if len(story_context) > 1000 else story_context
    solution = code_patch[:4000] if len(code_patch) > 4000 else code_patch
    
    techniques_list = "\n".join([f"- {t}" for t in techniques]) if techniques else "- Production-ready implementation"
    tags_str = ", ".join([f'"{t}"' for t in tags])
    
    return f'''---
id: "{rollout_id}_golden"
generated_at: "{datetime.utcnow().isoformat()}"
source: "retrospective"
score: {score:.3f}
tags: [{tags_str}]
---

## Problem
{problem}

## Solution
```python
{solution}
```

## Key Techniques
{techniques_list}
'''


def process_trace_file(
    trace_path: Path,
    category: str,
    min_score: float,
    output_dir: Path
) -> Optional[str]:
    """Process trace file and generate example if successful."""
    try:
        trace = json.loads(trace_path.read_text())
    except (json.JSONDecodeError, IOError) as e:
        print(f"[WARN] Failed to read {trace_path}: {e}")
        return None
    
    # Check success criteria
    score = trace.get('score', 0)
    if score < min_score:
        return None
    
    if not trace.get('success', False):
        return None
    
    # Extract fields
    rollout_id = trace.get('rollout_id', trace_path.stem)
    story_context = trace.get('story_context', trace.get('instruction', ''))
    code_patch = trace.get('code_patch', '')
    
    if not story_context or not code_patch:
        return None
    
    # Generate example
    techniques = extract_key_techniques(code_patch)
    tags = [category, "auto-generated", "retrospective"]
    
    content = generate_example_content(
        rollout_id=rollout_id,
        story_context=story_context,
        code_patch=code_patch,
        techniques=techniques,
        tags=tags,
        score=score
    )
    
    # Write output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{rollout_id}_golden.example.md"
    output_path.write_text(content)
    
    return str(output_path)


def run_retrospective(
    trace_dir: Path,
    category: str,
    output_dir: Path,
    min_score: float = 0.8,
    limit: int = 20
) -> List[str]:
    """Scan traces and generate golden examples."""
    generated = []
    
    if not trace_dir.exists():
        print(f"[ERROR] Trace directory not found: {trace_dir}")
        return generated
    
    # Find trace files
    trace_files = list(trace_dir.glob("**/*.json"))
    print(f"[INFO] Found {len(trace_files)} trace files")
    
    for trace_path in trace_files[:limit]:
        result = process_trace_file(trace_path, category, min_score, output_dir)
        if result:
            print(f"[OK] Generated: {result}")
            generated.append(result)
    
    print(f"\n[SUMMARY] Generated {len(generated)} examples from {len(trace_files)} traces")
    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate Golden Examples from Traces")
    parser.add_argument("--trace-dir", type=Path, default=Path(".dspy_cache/traces"),
                        help="Directory containing trace JSON files")
    parser.add_argument("--category", "-c", required=True, help="Category for examples")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: golden-examples/{category})")
    parser.add_argument("--min-score", type=float, default=0.8,
                        help="Minimum score threshold")
    parser.add_argument("--limit", type=int, default=20,
                        help="Maximum examples to generate")
    
    args = parser.parse_args()
    
    output_dir = args.output_dir or Path(f"golden-examples/{args.category}")
    
    print(f"\n{'='*60}")
    print(" Retrospective Generator")
    print(f"{'='*60}")
    print(f"  Trace Dir: {args.trace_dir}")
    print(f"  Category: {args.category}")
    print(f"  Output: {output_dir}")
    print(f"  Min Score: {args.min_score}")
    print(f"{'='*60}\n")
    
    run_retrospective(
        trace_dir=args.trace_dir,
        category=args.category,
        output_dir=output_dir,
        min_score=args.min_score,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
