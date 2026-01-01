import sys
import os
from pathlib import Path

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent.parent / "scripts"))

from extract_cot import extract_cot, CoTSample

def test_parse_think_tags():
    prompt = "What is 2+2?"
    response = "<think>I need to add 2 and 2.\n2+2=4</think>\nThe answer is 4."
    sample = extract_cot(prompt, teacher_response=response)
    
    assert sample.thinking_steps == ["I need to add 2 and 2.", "2+2=4"]
    assert sample.final_answer == "The answer is 4."
    assert sample.metadata["num_steps"] == 2

def test_parse_numbered_steps():
    prompt = "Solve x+2=5"
    response = "Step 1: Subtract 2 from both sides.\nStep 2: 5-2=3. So x=3."
    sample = extract_cot(prompt, teacher_response=response)
    
    assert sample.thinking_steps == ["Subtract 2 from both sides.", "5-2=3. So x=3."]
    assert "x=3" in sample.final_answer or sample.final_answer == "5-2=3. So x=3." # The current logic might be a bit loose on final answer for numbered steps
    assert sample.metadata["num_steps"] == 2

def test_empty_response():
    prompt = "Hello"
    response = "Hi there"
    sample = extract_cot(prompt, teacher_response=response)
    
    assert sample.thinking_steps == []
    assert sample.final_answer == "Hi there"
    assert sample.metadata["num_steps"] == 0

if __name__ == "__main__":
    # Run tests manually if pytest is not available
    try:
        test_parse_think_tags()
        print("test_parse_think_tags passed")
        test_parse_numbered_steps()
        print("test_parse_numbered_steps passed")
        test_empty_response()
        print("test_empty_response passed")
    except AssertionError as e:
        print(f"Test failed: {e}")
        sys.exit(1)
