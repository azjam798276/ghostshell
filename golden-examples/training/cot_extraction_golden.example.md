---
id: "cot_extraction_golden"
source_story: "ghostshell/stories/training/20260101_cot_extraction.story.md"
tags: ["training", "cot", "extraction", "python"]
---

## Problem
Extract Chain-of-Thought (CoT) traces from teacher model outputs.
- Parse `<think>...</think>` tags
- Handle "Step N:" numbered format
- Extract final answer after thinking
- Output as JSONL

## Solution
```python
# path: scripts/extract_cot.py
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Generator, List, Optional


@dataclass
class CoTSample:
    prompt: str
    thinking_steps: List[str]
    final_answer: str
    metadata: dict


def parse_think_tags(response: str) -> tuple[List[str], str]:
    """Extract content from <think> tags."""
    think_pattern = r'<think>(.*?)</think>'
    matches = re.findall(think_pattern, response, re.DOTALL)
    
    if matches:
        thinking = matches[0].strip()
        # Split into steps
        steps = [s.strip() for s in thinking.split('\n') if s.strip()]
        # Answer is after the last </think>
        answer = re.sub(think_pattern, '', response, flags=re.DOTALL).strip()
        return steps, answer
    
    return [], response


def parse_numbered_steps(response: str) -> tuple[List[str], str]:
    """Extract numbered reasoning steps."""
    step_pattern = r'(?:Step\s+\d+[.:]\s*)(.*?)(?=Step\s+\d+[.:]|$)'
    matches = re.findall(step_pattern, response, re.DOTALL | re.IGNORECASE)
    
    if matches:
        steps = [m.strip() for m in matches if m.strip()]
        # Find where steps end
        last_step = re.search(r'Step\s+\d+[.:][^S]*$', response, re.IGNORECASE | re.DOTALL)
        if last_step:
            end_pos = last_step.end()
            answer = response[end_pos:].strip() if end_pos < len(response) else steps[-1]
        else:
            answer = steps[-1] if steps else response
        return steps, answer
    
    return [], response


def extract_cot(prompt: str, response: str) -> CoTSample:
    """Extract CoT from teacher response."""
    # Try think tags first
    steps, answer = parse_think_tags(response)
    
    # Fall back to numbered steps
    if not steps:
        steps, answer = parse_numbered_steps(response)
    
    # Calculate metadata
    metadata = {
        'prompt_tokens': len(prompt.split()),
        'thinking_tokens': sum(len(s.split()) for s in steps),
        'answer_tokens': len(answer.split()),
        'num_steps': len(steps)
    }
    
    return CoTSample(
        prompt=prompt,
        thinking_steps=steps,
        final_answer=answer,
        metadata=metadata
    )


def process_file(
    input_path: Path,
    output_path: Path,
    skip_empty: bool = True
) -> int:
    """Process input file and write JSONL output."""
    count = 0
    
    with open(input_path) as f_in, open(output_path, 'w') as f_out:
        for line in f_in:
            try:
                data = json.loads(line)
                sample = extract_cot(data['prompt'], data['response'])
                
                if skip_empty and not sample.thinking_steps:
                    continue
                
                f_out.write(json.dumps(asdict(sample)) + '\n')
                count += 1
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Skipping malformed line: {e}")
                continue
    
    return count


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: extract_cot.py <input.jsonl> <output.jsonl>")
        sys.exit(1)
    
    count = process_file(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Extracted {count} CoT samples")
```

## Key Techniques
- Regex patterns for `<think>` tags and numbered steps
- Dataclass for structured output with type hints
- Streaming file processing for memory efficiency
- Graceful error handling with skip and warn
- Token counting in metadata for training analysis
