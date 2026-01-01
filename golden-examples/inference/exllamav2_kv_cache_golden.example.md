---
id: "exllamav2_kv_cache_golden"
source_url: "https://github.com/oobabooga/text-generation-webui/blob/main/modules/exllamav2.py"
source_repo: "oobabooga/text-generation-webui"
repo_stars: 45700
tags: ["inference", "exllamav2", "kv-cache", "quantization", "streaming"]
---

## Problem
Load ExLlamaV2 model with 8-bit KV cache for 65k context inference.
- Configure RoPE scaling for extended context
- Use quantized KV cache to fit in VRAM
- Implement streaming generation with dynamic batching
- Handle concurrent requests

## Solution
```python
# path: scripts/exllamav2_loader.py
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache, ExLlamaV2Cache_8bit
from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2DynamicJob
from pathlib import Path
from typing import Iterator


class ExLlamaV2Loader:
    """Load and serve ExLlamaV2 models with quantized KV cache."""
    
    def __init__(
        self,
        model_dir: str,
        max_seq_len: int = 65536,
        cache_8bit: bool = True,
        max_batch_size: int = 4,
        rope_scale: float = 4.0,
    ):
        self.model_dir = Path(model_dir)
        
        # Model configuration
        self.config = ExLlamaV2Config(str(self.model_dir))
        self.config.max_seq_len = max_seq_len
        self.config.rope_scale = rope_scale  # RoPE scaling for long context
        self.config.max_batch_size = max_batch_size
        
        # Load model
        self.model = ExLlamaV2(self.config)
        self.model.load()
        
        # Load tokenizer
        from exllamav2 import ExLlamaV2Tokenizer
        self.tokenizer = ExLlamaV2Tokenizer(self.config)
        
        # Use 8-bit quantized KV cache for memory efficiency
        if cache_8bit:
            self.cache = ExLlamaV2Cache_8bit(
                self.model, 
                max_seq_len=max_seq_len, 
                lazy=True
            )
        else:
            self.cache = ExLlamaV2Cache(
                self.model, 
                max_seq_len=max_seq_len, 
                lazy=True
            )
        
        # Dynamic generator for continuous batching
        self.generator = ExLlamaV2DynamicGenerator(
            model=self.model,
            cache=self.cache,
            tokenizer=self.tokenizer,
        )
    
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_strings: list = None,
    ) -> Iterator[str]:
        """Stream tokens from generation."""
        from exllamav2.generator import ExLlamaV2Sampler
        
        # Tokenize input
        input_ids = self.tokenizer.encode(prompt)
        
        # Configure sampling
        gen_settings = ExLlamaV2Sampler.Settings()
        gen_settings.temperature = temperature
        gen_settings.top_p = top_p
        
        # Stop conditions
        stop_conditions = [self.tokenizer.eos_token_id]
        if stop_strings:
            for s in stop_strings:
                stop_conditions.append(s)
        
        # Create generation job
        job = ExLlamaV2DynamicJob(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            gen_settings=gen_settings,
            stop_conditions=stop_conditions,
        )
        
        self.generator.enqueue(job)
        
        # Stream tokens
        while not job.is_finished:
            results = self.generator.iterate()
            for result in results:
                if result["stage"] == "streaming":
                    yield result["text"]
    
    def get_memory_usage(self) -> dict:
        """Return current memory usage."""
        import torch
        return {
            "allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "reserved_gb": torch.cuda.memory_reserved() / 1e9,
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        }


# Usage
if __name__ == "__main__":
    loader = ExLlamaV2Loader(
        model_dir="./models/ghostshell-12b-exl2",
        max_seq_len=65536,
        cache_8bit=True,
    )
    
    prompt = "Explain quantum computing step by step:"
    for token in loader.generate_stream(prompt, max_new_tokens=512):
        print(token, end="", flush=True)
```

## Key Techniques
- **8-bit KV cache**: `ExLlamaV2Cache_8bit` reduces cache memory by 50%
- **RoPE scaling**: `rope_scale=4.0` extends context from 16k to 65k
- **Lazy allocation**: Cache grows on-demand as context increases
- **Continuous batching**: `ExLlamaV2DynamicGenerator` handles concurrent requests
- **Streaming generation**: Yields tokens as they're generated
