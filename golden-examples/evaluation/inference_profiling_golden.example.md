---
id: "inference_profiling_golden"
source_url: "https://github.com/huggingface/optimum-benchmark"
tags: ["evaluation", "profiling", "latency", "memory", "benchmark"]
---

## Problem
Profile inference performance: latency, throughput, memory usage.
- Measure time-to-first-token (TTFT)
- Track tokens per second generation speed
- Monitor GPU memory allocation
- Compare different configurations

## Solution
```python
# path: scripts/benchmark_inference.py
import torch
import time
from dataclasses import dataclass
from typing import List, Optional
from contextlib import contextmanager


@dataclass
class BenchmarkResult:
    """Inference benchmark results."""
    ttft_ms: float  # Time to first token (ms)
    tokens_per_second: float
    total_time_ms: float
    tokens_generated: int
    memory_peak_gb: float
    memory_allocated_gb: float


class InferenceProfiler:
    """Profile model inference performance."""
    
    def __init__(self, model_loader):
        self.model = model_loader
        torch.cuda.reset_peak_memory_stats()
    
    @contextmanager
    def track_memory(self):
        """Context manager for memory tracking."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        yield
        torch.cuda.synchronize()
    
    def benchmark_generation(
        self,
        prompt: str,
        max_tokens: int = 128,
        warmup_runs: int = 2,
        benchmark_runs: int = 5,
    ) -> BenchmarkResult:
        """Run generation benchmark."""
        
        # Warmup
        for _ in range(warmup_runs):
            list(self.model.generate_stream(prompt, max_new_tokens=32))
        
        torch.cuda.synchronize()
        
        ttft_times = []
        total_times = []
        token_counts = []
        
        for _ in range(benchmark_runs):
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            first_token_time = None
            token_count = 0
            
            for token in self.model.generate_stream(prompt, max_new_tokens=max_tokens):
                if first_token_time is None:
                    torch.cuda.synchronize()
                    first_token_time = time.perf_counter()
                token_count += 1
            
            torch.cuda.synchronize()
            end_time = time.perf_counter()
            
            if first_token_time:
                ttft_times.append((first_token_time - start_time) * 1000)
            total_times.append((end_time - start_time) * 1000)
            token_counts.append(token_count)
        
        # Calculate averages
        avg_ttft = sum(ttft_times) / len(ttft_times) if ttft_times else 0
        avg_total = sum(total_times) / len(total_times)
        avg_tokens = sum(token_counts) / len(token_counts)
        
        # Generation time (excluding prefill)
        gen_time_s = (avg_total - avg_ttft) / 1000
        tokens_per_sec = (avg_tokens - 1) / gen_time_s if gen_time_s > 0 else 0
        
        return BenchmarkResult(
            ttft_ms=avg_ttft,
            tokens_per_second=tokens_per_sec,
            total_time_ms=avg_total,
            tokens_generated=int(avg_tokens),
            memory_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            memory_allocated_gb=torch.cuda.memory_allocated() / 1e9,
        )
    
    def run_benchmark_suite(
        self,
        prompts: List[str],
        context_lengths: List[int] = [1024, 4096, 16384, 65536],
    ) -> dict:
        """Run full benchmark suite."""
        results = {}
        
        for ctx_len in context_lengths:
            # Generate prompt of target length
            long_prompt = prompts[0] * (ctx_len // len(prompts[0]))
            long_prompt = long_prompt[:ctx_len]
            
            try:
                result = self.benchmark_generation(
                    prompt=long_prompt,
                    max_tokens=128,
                    benchmark_runs=3,
                )
                results[f"ctx_{ctx_len}"] = {
                    "ttft_ms": result.ttft_ms,
                    "tok_per_sec": result.tokens_per_second,
                    "memory_gb": result.memory_peak_gb,
                }
                print(f"Context {ctx_len}: TTFT={result.ttft_ms:.1f}ms, "
                      f"{result.tokens_per_second:.1f} tok/s, "
                      f"Peak={result.memory_peak_gb:.2f}GB")
            except torch.cuda.OutOfMemoryError:
                results[f"ctx_{ctx_len}"] = {"error": "OOM"}
                print(f"Context {ctx_len}: OOM")
                torch.cuda.empty_cache()
        
        return results


if __name__ == "__main__":
    from exllamav2_loader import ExLlamaV2Loader
    
    loader = ExLlamaV2Loader(
        model_dir="./models/ghostshell-12b-exl2",
        cache_8bit=True,
    )
    
    profiler = InferenceProfiler(loader)
    results = profiler.run_benchmark_suite(
        prompts=["Explain the theory of relativity: "],
        context_lengths=[1024, 8192, 32768, 65536],
    )
```

## Key Techniques
- **TTFT measurement**: Separate prefill from generation timing
- **CUDA synchronization**: `torch.cuda.synchronize()` for accurate timing
- **Warmup runs**: Exclude first runs from benchmarks
- **Peak memory tracking**: `max_memory_allocated()` captures high-water mark
- **Context scaling**: Test performance across different input lengths
