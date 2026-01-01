---
id: "20260101_cot_extraction"
difficulty: "medium"
tags: ["training", "cot", "extraction", "llm"]
tech_stack: "Python 3.10+, Transformers, JSONL"
---

# User Story
As an ML engineer, I want to extract Chain-of-Thought (CoT) traces from the teacher model, so I can create training data for the student model.

# Context & Constraints
**Interface Requirements:**
```python
def extract_cot(
    prompt: str,
    teacher_response: str
) -> CoTSample:
    """
    Parse teacher output to extract thinking steps.
    
    Returns:
        CoTSample with thinking_steps, final_answer, metadata
    """
```

**Input Format:**
- Teacher response with `<think>...</think>` tags
- Or responses with numbered reasoning steps

**Performance Thresholds:**
| Metric | Threshold |
|--------|-----------|
| Parsing accuracy | >95% |
| Processing speed | >100 samples/sec |
| Memory usage | <500MB for 10k samples |

# Acceptance Criteria
- [ ] **Parse Think Tags:** Extract content between `<think>` and `</think>`
- [ ] **Parse Numbered Steps:** Handle "Step 1:", "Step 2:" format
- [ ] **Final Answer:** Extract text after thinking section
- [ ] **Metadata:** Include token counts, thinking length
- [ ] **JSONL Output:** Write valid JSONL with proper escaping
- [ ] **Error Handling:** Skip malformed samples with warning
- [ ] **Streaming:** Process large files without loading all into memory
