---
id: "synthetic_data_generation_golden"
tags: ["data", "synthetic", "cot", "teacher", "generation"]
---

## Problem
Generate synthetic reasoning data using a teacher model for distillation.
- Prompt teacher with complex reasoning tasks
- Extract thinking traces and final answers
- Filter low-quality samples
- Output as JSONL for training

## Solution
```python
# path: scripts/generate_synthetic.py
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, Optional
import time


@dataclass
class ReasoningSample:
    prompt: str
    thinking: list[str]
    answer: str
    metadata: dict


def create_reasoning_prompt(task: str, topic: str) -> str:
    """Create prompt that elicits step-by-step reasoning."""
    return f"""Solve the following {task} problem step by step.
Show your complete reasoning process, then provide the final answer.

Problem: {topic}

Think through this carefully, showing each step of your reasoning."""


def parse_teacher_response(response: str) -> tuple[list[str], str]:
    """Extract reasoning steps and final answer from response."""
    # Try to find explicit thinking markers
    think_pattern = r'<think>(.*?)</think>'
    think_match = re.search(think_pattern, response, re.DOTALL)
    
    if think_match:
        thinking_text = think_match.group(1).strip()
        answer = re.sub(think_pattern, '', response, flags=re.DOTALL).strip()
    else:
        # Split on common answer markers
        answer_markers = [
            r'\n(?:Therefore|Thus|So|Hence|The answer is|Final answer)',
            r'\n\*\*(?:Answer|Solution|Result)\*\*',
        ]
        
        split_point = len(response)
        for marker in answer_markers:
            match = re.search(marker, response, re.IGNORECASE)
            if match and match.start() < split_point:
                split_point = match.start()
        
        thinking_text = response[:split_point].strip()
        answer = response[split_point:].strip()
    
    # Parse thinking into steps
    steps = []
    for line in thinking_text.split('\n'):
        line = line.strip()
        if line and not line.startswith('#'):
            # Remove step numbers
            line = re.sub(r'^(?:Step\s*\d+[.:]\s*|\d+[.)]\s*)', '', line)
            if line:
                steps.append(line)
    
    return steps, answer


def generate_dataset(
    teacher_model,
    task_prompts: list[tuple[str, str]],  # (task_type, topic)
    output_path: Path,
    min_thinking_steps: int = 3,
    max_retries: int = 2,
) -> int:
    """Generate reasoning dataset from teacher model."""
    
    samples_written = 0
    
    with open(output_path, 'w') as f:
        for task_type, topic in task_prompts:
            prompt = create_reasoning_prompt(task_type, topic)
            
            for attempt in range(max_retries + 1):
                try:
                    # Generate from teacher
                    response = teacher_model.generate(
                        prompt,
                        max_tokens=2048,
                        temperature=0.7,
                    )
                    
                    # Parse response
                    thinking, answer = parse_teacher_response(response)
                    
                    # Quality filter
                    if len(thinking) < min_thinking_steps:
                        if attempt < max_retries:
                            continue
                        print(f"Skipping: insufficient reasoning steps for '{topic[:50]}'")
                        break
                    
                    if len(answer) < 10:
                        if attempt < max_retries:
                            continue
                        print(f"Skipping: answer too short for '{topic[:50]}'")
                        break
                    
                    # Create sample
                    sample = ReasoningSample(
                        prompt=prompt,
                        thinking=thinking,
                        answer=answer,
                        metadata={
                            'task_type': task_type,
                            'num_steps': len(thinking),
                            'answer_length': len(answer),
                            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                        }
                    )
                    
                    f.write(json.dumps(asdict(sample)) + '\n')
                    samples_written += 1
                    break
                    
                except Exception as e:
                    print(f"Error generating for '{topic[:30]}': {e}")
                    if attempt == max_retries:
                        break
                    time.sleep(1)
    
    return samples_written


# Example task prompts
MATH_TASKS = [
    ("algebra", "If 3x + 7 = 22, what is the value of x?"),
    ("algebra", "Solve for y: 2y - 5 = 3y + 10"),
    ("geometry", "A circle has radius 5. What is its area?"),
]

LOGIC_TASKS = [
    ("deduction", "All cats are mammals. Whiskers is a cat. What can we conclude?"),
    ("puzzle", "A farmer needs to cross a river with a fox, chicken, and grain..."),
]

if __name__ == "__main__":
    from teacher_loader import TeacherLoader
    
    teacher = TeacherLoader(model_path="./models/kimi-k2")
    
    all_tasks = MATH_TASKS + LOGIC_TASKS
    
    count = generate_dataset(
        teacher_model=teacher,
        task_prompts=all_tasks,
        output_path=Path("data/cot_pairs/synthetic_v1.jsonl"),
        min_thinking_steps=3,
    )
    
    print(f"Generated {count} samples")
```

## Key Techniques
- **Elicitation prompts**: Explicitly request step-by-step reasoning
- **Multi-format parsing**: Handle `<think>` tags and natural step patterns
- **Quality filtering**: Minimum thinking steps and answer length
- **Retry logic**: Re-generate if quality criteria not met
- **Metadata tracking**: Task type, timestamps for dataset analysis
