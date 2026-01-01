---
id: "exl2_quantization_golden"
source_url: "https://github.com/turboderp-org/exllamav2/blob/master/convert.py"
source_repo: "turboderp-org/exllamav2"
repo_stars: 4400
tags: ["inference", "quantization", "exl2", "calibration", "exlo"]
---

## Problem
Convert Hugging Face models (safetensors) to ExLlamaV2 (EXL2) format.
- Perform two-pass quantization (measurement + quantization)
- Optimize bit allocation based on layer sensitivity
- Calibrate using representative dataset
- Validate output perplexity/quality

## Solution
```python
# path: scripts/quantize_exl2.py
#!/usr/bin/env python3
"""
EXL2 Quantization Workflow
Wrapper for exllamav2.convert
"""
import subprocess
import json
import os
from pathlib import Path
import argparse

def convert_to_exl2(
    model_path: str,
    output_dir: str,
    target_bpw: float = 4.0,
    calibration_rows: int = 100,
    length: int = 2048,
    measurement_path: str = None,
    calibration_dataset: str = None,
):
    """
    Two-pass EXL2 quantization.
    
    Args:
        model_path: Path to HF model (safetensors)
        output_dir: Output directory for EXL2
        target_bpw: Bits per weight (2.0-8.0)
        calibration_rows: Number of calibration samples
        length: Context length for calibration
        measurement_path: Path to save/load measurement.json
        calibration_dataset: Custom .parquet calibration data
    """
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define measurement file path
    if not measurement_path:
        measurement_path = output_dir / "measurement.json"
    else:
        measurement_path = Path(measurement_path)

    # Step 1: Measurement pass
    # This pass analyzes the model to determine efficient bit allocation strategies
    if measurement_path.exists():
        print(f"Using existing measurement: {measurement_path}")
    else:
        print("=== MEASUREMENT PASS ===")
        print(f"This may take a while (e.g., 1-2 hours for 70B model)...")
        cmd = [
            "python", "-m", "exllamav2.convert",
            "-i", str(model_path),
            "-o", str(output_dir),
            "-m", str(measurement_path),  # Save measurement
            "-om",  # Measurement only
            "-r", str(calibration_rows),
            "-l", str(length),
        ]
        if calibration_dataset:
            cmd += ["-c", calibration_dataset]
        
        try:
            subprocess.run(cmd, check=True)
            print(f"Measurement saved to {measurement_path}")
        except subprocess.CalledProcessError as e:
            print(f"Measurement pass failed: {e}")
            return

    # Step 2: Quantization pass
    # This pass applies the quantization using the measurement data
    print(f"=== QUANTIZATION PASS ({target_bpw} bpw) ===")
    quant_output = output_dir / f"{target_bpw}bpw"
    cmd = [
        "python", "-m", "exllamav2.convert",
        "-i", str(model_path),
        "-o", str(output_dir),
        "-cf", str(quant_output),  # Output folder
        "-m", str(measurement_path),  # Use measurement
        "-nr",  # No re-measurement
        "-b", str(target_bpw),  # Target bits per weight
    ]
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Quantization pass failed: {e}")
        return
    
    # Validate output
    config_path = quant_output / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        print(f"✓ Quantization complete!")
        print(f"  Model: {config.get('model_type', 'unknown')}")
        print(f"  Average BPW: {config.get('bits_per_weight', 'N/A')}")
        print(f"  Output: {quant_output}")
    else:
        raise RuntimeError("Quantization failed: config.json not found")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXL2 Quantizer")
    parser.add_argument("--model", required=True, help="Input model path")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--bpw", type=float, default=4.5, help="Target bits per weight")
    
    args = parser.parse_args()
    
    convert_to_exl2(
        model_path=args.model,
        output_dir=args.output,
        target_bpw=args.bpw
    )
```

## Key Techniques
- **Two-Pass Process**: Separates error measurement from actual quantization, allowing multiple BPW targets from one measurement.
- **Measurement Caching**: Saves `measurement.json` to reuse costly analysis step.
- **Adaptive Bit Allocation**: Allocates more bits to sensitive layers based on calibration data, improving perplexity per byte.
- **Calibration Context**: Uses a sequence length (e.g., 2048) during measurement to capture long-range dependencies.
- **ExLlamaV2 Native**: Produces `.exl2` files directly compatible with the high-performance ExLlamaV2 loader.
