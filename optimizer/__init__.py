"""
Ghostshell Optimizer Package

DSPy-based skill optimization for distillation pipeline.
"""

from optimizer.distillation_adapter import DistillationAdapter
from optimizer.training_metric import TrainingMetric
from optimizer.example_loader import load_examples_from_dir
from optimizer.reflection_lm import CLIReflectionLM, MockReflectionLM

__all__ = [
    'DistillationAdapter',
    'TrainingMetric', 
    'load_examples_from_dir',
    'CLIReflectionLM',
    'MockReflectionLM',
]

