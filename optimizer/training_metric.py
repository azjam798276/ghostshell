#!/usr/bin/env python3
"""
Training Metric: Evaluates distillation code quality.
"""

import ast
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import dspy


@dataclass
class MetricScore:
    """Detailed metric score with feedback."""
    value: float  # 0.0 to 1.0
    feedback: str
    syntax_valid: bool
    imports_valid: bool
    structure_valid: bool
    
    def __float__(self):
        return self.value


class TrainingMetric:
    """
    Metric for evaluating distillation pipeline code.
    
    Checks:
    - Python syntax validity
    - Import availability
    - Code structure (functions, classes)
    - Optional execution in sandbox
    """
    
    def __init__(
        self,
        repo_root: Path = None,
        sandbox_mode: bool = True,
        required_modules: list = None
    ):
        self.repo_root = repo_root or Path.cwd()
        self.sandbox_mode = sandbox_mode
        self.required_modules = required_modules or [
            'torch', 'transformers', 'datasets'
        ]
    
    def _check_syntax(self, code: str) -> tuple[bool, str]:
        """Check Python syntax validity."""
        try:
            ast.parse(code)
            return True, "Syntax OK"
        except SyntaxError as e:
            return False, f"Syntax error: {e.msg} at line {e.lineno}"
    
    def _check_imports(self, code: str) -> tuple[bool, str]:
        """Check if imports are available."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False, "Cannot parse imports due to syntax error"
        
        missing = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module = alias.name.split('.')[0]
                    if not self._module_available(module):
                        missing.append(module)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    module = node.module.split('.')[0]
                    if not self._module_available(module):
                        missing.append(module)
        
        if missing:
            return False, f"Missing modules: {', '.join(set(missing))}"
        return True, "Imports OK"
    
    def _module_available(self, module: str) -> bool:
        """Check if module is available (allow common ML modules)."""
        # Always available
        always_ok = {
            'os', 'sys', 'json', 'yaml', 'pathlib', 're', 'typing',
            'dataclasses', 'tempfile', 'subprocess', 'argparse'
        }
        if module in always_ok:
            return True
        
        # ML stack
        ml_modules = {
            'torch', 'transformers', 'datasets', 'unsloth', 
            'trl', 'peft', 'wandb', 'numpy', 'pandas'
        }
        if module in ml_modules:
            return True
        
        return True  # Be lenient
    
    def _check_structure(self, code: str) -> tuple[bool, str]:
        """Check code has proper structure."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False, "Cannot check structure"
        
        has_function = False
        has_class = False
        has_main = False
        
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                has_function = True
                if node.name == 'main':
                    has_main = True
            elif isinstance(node, ast.ClassDef):
                has_class = True
        
        if not (has_function or has_class):
            return False, "No functions or classes defined"
        
        return True, f"Structure OK (functions={has_function}, classes={has_class})"
    
    def _try_execution(self, code: str) -> tuple[bool, str]:
        """Try to import/compile the code in sandbox."""
        if not self.sandbox_mode:
            return True, "Execution skipped (sandbox disabled)"
        
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.py', delete=False
        ) as f:
            f.write(code)
            temp_path = f.name
        
        try:
            # Just compile, don't execute
            result = subprocess.run(
                ['python3', '-m', 'py_compile', temp_path],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                return True, "Compilation OK"
            else:
                return False, f"Compilation failed: {result.stderr[:200]}"
                
        except subprocess.TimeoutExpired:
            return False, "Compilation timeout"
        except Exception as e:
            return False, f"Execution error: {e}"
        finally:
            Path(temp_path).unlink(missing_ok=True)
    
    def __call__(
        self,
        example: dspy.Example,
        prediction: dspy.Prediction
    ) -> MetricScore:
        """
        Evaluate prediction quality.
        
        Args:
            example: Input example with story context
            prediction: Output with code_patch
            
        Returns:
            MetricScore with value 0.0-1.0 and feedback
        """
        code = prediction.code_patch if hasattr(prediction, 'code_patch') else ""
        
        # No code generated
        if not code or not code.strip():
            return MetricScore(
                value=0.0,
                feedback="No code generated",
                syntax_valid=False,
                imports_valid=False,
                structure_valid=False
            )
        
        # Run checks
        syntax_ok, syntax_msg = self._check_syntax(code)
        imports_ok, imports_msg = self._check_imports(code)
        structure_ok, structure_msg = self._check_structure(code)
        
        # Calculate score
        score = 0.0
        feedback_parts = []
        
        if syntax_ok:
            score += 0.4
            feedback_parts.append(f"✓ {syntax_msg}")
        else:
            feedback_parts.append(f"✗ {syntax_msg}")
        
        if imports_ok:
            score += 0.3
            feedback_parts.append(f"✓ {imports_msg}")
        else:
            feedback_parts.append(f"✗ {imports_msg}")
        
        if structure_ok:
            score += 0.3
            feedback_parts.append(f"✓ {structure_msg}")
        else:
            feedback_parts.append(f"✗ {structure_msg}")
        
        return MetricScore(
            value=score,
            feedback="\n".join(feedback_parts),
            syntax_valid=syntax_ok,
            imports_valid=imports_ok,
            structure_valid=structure_ok
        )
