#!/usr/bin/env python3
"""
Distillation Adapter: Executes skills against stories using Gemini CLI.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import dspy


class DistillationAdapter(dspy.Module):
    """
    Adapter that bridges DSPy optimization with Gemini CLI execution.
    
    Sends story context and skill instructions to Gemini, parses code output.
    """
    
    def __init__(
        self,
        gemini_binary: str = "gemini",
        repo_root: Path = None,
        base_instruction: str = "",
        demos: List[str] = None,
        timeout: int = 120
    ):
        super().__init__()
        self.gemini_binary = gemini_binary
        self.repo_root = repo_root or Path.cwd()
        self.base_instruction = base_instruction
        self.demos = demos or []
        self.timeout = timeout
    
    def _build_prompt(self, story_context: str, tech_stack: str) -> str:
        """Build full prompt with skill, demos, and story."""
        parts = [
            "# Skill Definition",
            self.base_instruction,
            "",
        ]
        
        # Add demos if available
        if self.demos:
            parts.append("# Reference Examples")
            for i, demo in enumerate(self.demos, 1):
                parts.append(f"\n## Example {i}")
                parts.append(demo)
            parts.append("")
        
        # Add story
        parts.extend([
            "# Current Task",
            f"Tech Stack: {tech_stack}",
            "",
            story_context,
            "",
            "# Instructions",
            "Generate the Python code that satisfies all acceptance criteria.",
            "Output ONLY the code, wrapped in ```python code blocks.",
        ])
        
        return "\n".join(parts)
    
    def _extract_code(self, output: str) -> str:
        """Extract code blocks from Gemini output."""
        import re
        
        # Find Python code blocks
        pattern = r'```python\n(.*?)```'
        matches = re.findall(pattern, output, re.DOTALL)
        
        if matches:
            return "\n\n".join(matches)
        
        # Try generic code blocks
        pattern = r'```\n(.*?)```'
        matches = re.findall(pattern, output, re.DOTALL)
        
        if matches:
            return "\n\n".join(matches)
        
        return ""
    
    def forward(
        self,
        story_context: str,
        tech_stack: str
    ) -> dspy.Prediction:
        """
        Execute skill against story and return code prediction.
        
        Args:
            story_context: Full story markdown content
            tech_stack: Technology stack description
            
        Returns:
            Prediction with code_patch, reasoning, raw_output
        """
        prompt = self._build_prompt(story_context, tech_stack)
        
        # Write prompt to temp file
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.md', delete=False
        ) as f:
            f.write(prompt)
            prompt_path = f.name
        
        try:
            # Execute Gemini CLI with --yolo for non-interactive mode
            # Read prompt from file using shell redirection
            result = subprocess.run(
                [
                    self.gemini_binary,
                    "--yolo",
                    prompt  # Full prompt as positional argument
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=str(self.repo_root),
                env={**os.environ, "NO_COLOR": "1"}
            )
            
            raw_output = result.stdout
            
            # Handle non-zero exit (Gemini may exit 130 on success)
            if result.returncode not in [0, 130]:
                raw_output = result.stderr or raw_output
            
            # Extract code
            code_patch = self._extract_code(raw_output)
            
            return dspy.Prediction(
                code_patch=code_patch,
                reasoning=raw_output[:500] if raw_output else "",
                raw_output=raw_output,
                success=len(code_patch) > 0
            )
            
        except subprocess.TimeoutExpired:
            return dspy.Prediction(
                code_patch="",
                reasoning="Timeout: Gemini CLI exceeded time limit",
                raw_output="",
                success=False
            )
        except Exception as e:
            return dspy.Prediction(
                code_patch="",
                reasoning=f"Error: {str(e)}",
                raw_output="",
                success=False
            )
        finally:
            Path(prompt_path).unlink(missing_ok=True)
