#!/usr/bin/env python3
"""
Reflection LM: DSPy LM adapter for Gemini CLI.

Allows using the local Gemini CLI as a DSPy language model for
instruction reflection and optimization.
"""

import json
import os
import subprocess
from typing import List, Optional

import dspy


class CLIReflectionLM(dspy.LM):
    """
    Adapter to use the Gemini CLI as a DSPy LM.
    
    This allows using the user's authenticated CLI for the 'Teacher' agent
    in COPRO optimization loops.
    """
    
    def __init__(
        self,
        binary_path: str = "gemini",
        model: str = "gemini-cli",
        timeout: int = 120
    ):
        super().__init__(model=model)
        self.binary_path = binary_path
        self.timeout = timeout

    def basic_request(self, prompt: str, **kwargs):
        """DSPy abstract method - not used."""
        pass

    def __call__(self, prompt=None, messages=None, **kwargs):
        """DSPy calls this method."""
        return self.forward(prompt, messages=messages, **kwargs)

    def forward(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List] = None,
        **kwargs
    ) -> List[str]:
        """
        Execute prompt via Gemini CLI and return response.
        
        Args:
            prompt: Direct prompt string
            messages: Chat message history (uses last message)
            
        Returns:
            List containing single response string
        """
        prompt_str = prompt or ""
        if not prompt_str and messages:
            # Use last message from chat history
            prompt_str = str(messages[-1]) if isinstance(messages, list) else str(messages)

        try:
            # Build CLI arguments - use positional prompt with --yolo for non-interactive
            cli_args = [
                self.binary_path,
                "--yolo",  # Auto-accept (non-interactive)
                prompt_str  # Positional prompt
            ]
            
            # Support GEMINI_MODEL env var
            model_env = os.environ.get("GEMINI_MODEL")
            if model_env:
                cli_args.insert(1, "--model")
                cli_args.insert(2, model_env)
            
            # Execute CLI
            process = subprocess.Popen(
                cli_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                env={**os.environ, "NO_COLOR": "1"}  # Disable color output
            )
            
            try:
                stdout, stderr = process.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise TimeoutError(f"CLI timed out after {self.timeout}s")
            
            content = stdout.strip()
            
            # Handle non-zero exit - Gemini CLI may exit 130 on success
            if process.returncode not in [0, 130] and not content:
                content = stderr.strip() if stderr else "No response from CLI"

            # DSPy expects a list of strings
            return [content]

        except Exception as e:
            raise RuntimeError(f"CLI LM error: {e}")


class MockReflectionLM(dspy.LM):
    """
    Mock LM for testing without Gemini CLI.
    
    Returns predefined responses for instruction mutation proposals.
    """
    
    def __init__(self, model: str = "mock-lm"):
        super().__init__(model=model)
        self.call_count = 0
        
    def basic_request(self, prompt: str, **kwargs):
        pass

    def __call__(self, prompt=None, messages=None, **kwargs):
        return self.forward(prompt, messages=messages, **kwargs)

    def forward(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List] = None,
        **kwargs
    ) -> List[str]:
        """Return mock instruction mutation."""
        self.call_count += 1
        
        # Generate a mock instruction improvement
        mock_response = f"""
Based on the feedback, here is an improved instruction:

## Improved Instruction

You are a senior ML engineer specializing in distillation pipelines.
When implementing training scripts:
1. Always validate input paths exist before loading
2. Use gradient checkpointing for memory efficiency
3. Log training metrics to WandB
4. Handle CUDA OOM gracefully with batch size reduction
5. Save checkpoints every 100 steps

[Iteration {self.call_count}]
"""
        return [mock_response]
