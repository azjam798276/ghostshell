---
id: "quality_filter_golden"
source_url: "https://github.com/IISuperluminaLII/1-50B_MoEMLALatentLLM/blob/main/src/data/quality_filters.py"
tags: ["data", "quality", "filter", "heuristics", "kenlm", "slop-removal"]
---

## Problem
Filter "slop" and low-quality text from training data using a combination of heuristics and perplexity.
- Remove "As an AI" refusals and clichés
- Filter based on length, alpha ratio, and repetition
- Use KenLM to filter incoherent text (high perplexity)
- Stream large datasets cleanly

## Solution
```python
# path: scripts/filter_quality.py
import kenlm
import re
import json
from typing import List

class HeuristicSlopFilter:
    """Filters AI-generated 'slop' with pattern matching."""
    
    SLOP_PATTERNS = [
        r"as an ai (language )?model",
        r"i (don't|do not|cannot|can't) have (personal|the ability)",
        r"i (am|'m) (just|only) (an? )?(ai|language model|chatbot)",
        r"my (knowledge|training) (was )?(cut ?off|stopped)",
        r"(feel free to|don't hesitate to) (ask|reach out)",
        r"(regenerate|try again) (if |your )?(response|answer)",
    ]
    
    def __init__(self, min_words: int = 50, min_alpha_ratio: float = 0.6):
        self.min_words = min_words
        self.min_alpha_ratio = min_alpha_ratio
        self.slop_regex = re.compile("|".join(self.SLOP_PATTERNS), re.IGNORECASE)
    
    def filter(self, text: str) -> bool:
        """Returns True if text passes all heuristics."""
        # Check for AI assistant phrases
        if self.slop_regex.search(text):
            return False
        
        # Word count filter
        words = text.split()
        if len(words) < self.min_words:
            return False
        
        # Alpha ratio (avoid tables, code dumps without explanation)
        alpha_count = sum(1 for c in text if c.isalpha())
        if len(text) > 0 and alpha_count / len(text) < self.min_alpha_ratio:
            return False
        
        # Repetition check (avoid copypasta cycles)
        unique_words = set(words)
        if len(words) > 0 and len(unique_words) / len(words) < 0.3:
            return False
        
        # Excessive line breaks (forum spam/logs)
        line_breaks = text.count('\n')
        if len(text) > 0 and line_breaks / len(text) > 0.1:
            return False
        
        return True

class KenLMPerplexityFilter:
    """KenLM perplexity-based quality gate."""
    
    def __init__(self, model_path: str, max_ppl: float = 1000.0):
        """
        Args:
            model_path: Path to .arpa or .bin KenLM model
            max_ppl: Maximum perplexity (lower = better quality)
        """
        try:
            self.model = kenlm.Model(model_path)
            self.enabled = True
        except Exception as e:
            print(f"Warning: Could not load KenLM model: {e}")
            self.enabled = False
            
        self.max_ppl = max_ppl
    
    def compute_perplexity(self, text: str) -> float:
        """Compute perplexity using KenLM."""
        if not self.enabled: return 0.0
        
        log_prob = self.model.score(text)
        words = text.split()
        num_words = max(len(words), 1)
        return 10 ** (-log_prob / num_words)
    
    def filter(self, text: str) -> bool:
        """Returns True if perplexity < threshold."""
        if not self.enabled: return True
        ppl = self.compute_perplexity(text)
        return ppl <= self.max_ppl

# Combined filter pipeline
def filter_dataset(input_path: str, output_path: str, kenlm_path: str):
    heuristic_filter = HeuristicSlopFilter(min_words=50)
    kenlm_filter = KenLMPerplexityFilter(kenlm_path, max_ppl=1000)
    
    kept = 0
    total = 0
    
    with open(input_path) as f_in, open(output_path, "w") as f_out:
        for line in f_in:
            try:
                data = json.loads(line)
                text = data.get("text", "")
                if not text and "instruction" in data:
                    text = f"{data['instruction']}\n{data.get('input', '')}\n{data['output']}"
                
                total += 1
                
                # Apply both filters
                if heuristic_filter.filter(text) and kenlm_filter.filter(text):
                    f_out.write(line)
                    kept += 1
            except json.JSONDecodeError:
                continue
    
    print(f"Filtering complete. Kept {kept}/{total} samples ({kept/total*100:.1f}%)")

if __name__ == "__main__":
    # Note: Requires 'wiki.arpa' or similar language model file
    filter_dataset("raw_data.jsonl", "clean_data.jsonl", "wiki.arpa")
```

## Key Techniques
- **AI Slop Detection**: Regex patterns identify standard LLM refusal and personality phrases
- **Perplexity Filtering**: Uses KenLM to score text coherence; high perplexity indicates garbage/gibberish
- **Alpha Ratio**: Filters out content that is primarily special characters (logs, data dumps)
- **Repetition Ratio**: Detects repeated token loops common in degenerated generation
- **Streaming Pipeline**: Processes line-by-line to handle datasets larger than RAM
