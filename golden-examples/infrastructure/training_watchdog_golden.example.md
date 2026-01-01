---
id: "training_watchdog_golden"
source_url: "https://github.com/open-mmlab/mmdetection/issues/10438"
tags: ["infrastructure", "orchestration", "watchdog", "auto-resume", "wandb"]
---

## Problem
Orchestrate long-running training jobs with automatic failure recovery.
- Monitor training process for crashes (OOM, CUDA errors, hiccups)
- Auto-resume from last checkpoint
- Alert verification via WandB/Slack
- Exponential backoff to prevent restart loops

## Solution
```python
# path: scripts/training_watchdog.py
#!/usr/bin/env python3
"""
Training watchdog with auto-resume on crash.
wraps the training command and monitors stdout/stderr.
"""
import subprocess
import time
import re
import os
from pathlib import Path
from typing import Optional, List
import sys

# Optional: Try implementing WandB for alerts
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

class TrainingWatchdog:
    """Monitors training job and auto-resumes from last checkpoint."""
    
    CRASH_PATTERNS = [
        r"CUDA out of memory",
        r"RuntimeError.*CUDA",
        r"Connection reset by peer",
        r"Killed",  # Linux OOM killer
        r"Segmentation fault",
        r"Transport endpoint is not connected",
    ]
    
    def __init__(
        self,
        command: List[str],
        checkpoint_dir: str,
        max_retries: int = 5,
        wandb_project: Optional[str] = None,
    ):
        self.command = command
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_retries = max_retries
        self.wandb_project = wandb_project
        self.crash_regex = re.compile("|".join(self.CRASH_PATTERNS))
        
        if HAS_WANDB and wandb_project:
            wandb.init(project=wandb_project, job_type="watchdog", resume="allow")

    def find_latest_checkpoint(self) -> Optional[Path]:
        """Find most recent checkpoint folder/file."""
        if not self.checkpoint_dir.exists():
            return None
        
        # Assumes standard HF/Unsloth format: checkpoint-100, checkpoint-200
        ckpts = sorted(
            self.checkpoint_dir.glob("checkpoint-*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        return ckpts[0] if ckpts else None
    
    def run_training(self, resume_path: Optional[Path] = None) -> subprocess.CompletedProcess:
        """Run training subprocess."""
        cmd = self.command.copy()
        
        if resume_path:
            print(f"Watchdog: Resuming from {resume_path}")
            # Ensure the training script supports --resume_from_checkpoint
            cmd += ["--resume_from_checkpoint", str(resume_path)]
        
        print(f"Watchdog executing: {' '.join(cmd)}")
        
        # Start Process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1, # Line buffered
        )
        
        # Monitor Loop
        last_line = ""
        try:
            for line in process.stdout:
                print(line, end="") # Passthrough output
                last_line = line
                
                if self.crash_regex.search(line):
                    print(f"\n❌ WATCHDOG: CRASH DETECTED -> {line.strip()}")
                    process.kill()
                    return subprocess.CompletedProcess(args=cmd, returncode=137, stdout=line)
                    
            process.wait()
            return subprocess.CompletedProcess(args=cmd, returncode=process.returncode)
            
        except KeyboardInterrupt:
            print("\nWatchdog stopped by user.")
            process.terminate()
            return subprocess.CompletedProcess(args=cmd, returncode=0)

    def run_loop(self):
        """Main retry loop."""
        attempt = 0
        
        while attempt < self.max_retries:
            attempt += 1
            print(f"\n--- Training Attempt {attempt}/{self.max_retries} ---")
            
            # Check for existing checkpoint
            last_ckpt = self.find_latest_checkpoint()
            
            if attempt > 1 and HAS_WANDB and self.wandb_project:
                 wandb.alert(
                    title="Training Restarted",
                    text=f"Attempt {attempt}. Resuming: {last_ckpt}",
                    level=wandb.AlertLevel.WARN
                )
            
            # Execute
            result = self.run_training(resume_path=last_ckpt)
            
            # 0 = Success
            if result.returncode == 0:
                print("\n✅ Training completed successfully.")
                if HAS_WANDB and self.wandb_project:
                    wandb.alert(title="Job Complete", text="Success", level=wandb.AlertLevel.INFO)
                return True
            
            # Failure
            print(f"\n⚠️ Training exited with code {result.returncode}")
            
            if attempt < self.max_retries:
                wait_time = 30 * attempt # Exponential backoff
                print(f"Restarting in {wait_time} seconds...")
                time.sleep(wait_time)
            
        print(f"\n❌ Failed after {self.max_retries} attempts.")
        if HAS_WANDB and self.wandb_project:
            wandb.alert(title="Job Failed", text="Max retries exceeded", level=wandb.AlertLevel.ERROR)
        return False

if __name__ == "__main__":
    # Example usage: python training_watchdog.py python train.py ...
    if len(sys.argv) < 2:
        print("Usage: python training_watchdog.py [command...]")
        sys.exit(1)
        
    cmd_args = sys.argv[1:]
    
    # Assume checkpoints are in ./output usually
    watchdog = TrainingWatchdog(
        command=cmd_args,
        checkpoint_dir="./output", 
        max_retries=3
    )
    
    success = watchdog.run_loop()
    sys.exit(0 if success else 1)
```

## Key Techniques
- **Subprocess line-buffering**: Reads stdout in real-time (`bufsize=1`) to prevent log lag and allow immediate crash detection.
- **Regex Log Parsing**: Scans for known fatal error signatures (OOM, Segfault, Connection Reset) that might hang a standard script.
- **Smart Resume**: Automatically locates the latest checkpoint folder modified by timestamp to resume training with minimal data loss.
- **Exponential Backoff**: Increases wait time between restarts (30s, 60s, 90s) to give the system/GPU time to recover (e.g., cool down or clear zombies).
- **External Alerting**: Integrates with WandB Alerts to notify engineers of restarts without needing constantly watch the terminal.
