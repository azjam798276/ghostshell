#!/usr/bin/env python3
"""
COPRO Runner: Standalone optimization script for skill instruction mutation.

Runs the COPRO optimization loop to iteratively improve skill instructions
based on feedback from training metric evaluations.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import dspy

from optimizer.distillation_adapter import DistillationAdapter
from optimizer.training_metric import TrainingMetric
from optimizer.example_loader import load_examples_from_dir, GoldenExample
from optimizer.reflection_lm import CLIReflectionLM, MockReflectionLM


def load_stories(stories_dir: Path, category: str) -> List[Path]:
    """Load story paths for a category."""
    category_dir = stories_dir / category
    if not category_dir.exists():
        return []
    return list(category_dir.glob("*.story.md"))


def load_skill(skill_dir: Path) -> tuple[str, str, Path]:
    """
    Load skill content.
    
    Returns:
        (frontmatter, instruction, target_path)
    """
    adapter_path = skill_dir / "adapter.md"
    skill_path = skill_dir / "SKILL.md"
    
    if adapter_path.exists():
        return "", adapter_path.read_text(), adapter_path
    
    if skill_path.exists():
        content = skill_path.read_text()
        # Split frontmatter
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                return f"---{parts[1]}---\n", parts[2].strip(), skill_path
        return "", content, skill_path
    
    raise FileNotFoundError(f"No skill file found in {skill_dir}")


def save_skill(
    target_path: Path,
    frontmatter: str,
    instruction: str,
    baseline: str,
    output_dir: Path,
    timestamp: str
):
    """Save optimized skill and generate diff."""
    # Save to skill file
    if frontmatter:
        content = f"{frontmatter}\n{instruction}"
    else:
        content = instruction
    target_path.write_text(content)
    
    # Save version
    versions_dir = output_dir / "skill_versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    version_path = versions_dir / f"{target_path.stem}_{timestamp}.md"
    version_path.write_text(content)
    
    # Generate diff
    import difflib
    diff = list(difflib.unified_diff(
        baseline.splitlines(keepends=True),
        instruction.splitlines(keepends=True),
        fromfile="baseline",
        tofile="optimized"
    ))
    
    if diff:
        diffs_dir = target_path.parent / "diffs"
        diffs_dir.mkdir(parents=True, exist_ok=True)
        diff_path = diffs_dir / f"run_{timestamp}.diff"
        diff_path.write_text("".join(diff))
        print(f"[INFO] Diff saved: {diff_path}")


def save_trace(
    trace_dir: Path,
    rollout_id: str,
    story_path: str,
    instruction: str,
    code_patch: str,
    score: float,
    success: bool
):
    """Save optimization trace for retrospective analysis."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    
    trace = {
        "rollout_id": rollout_id,
        "story_path": story_path,
        "instruction": instruction[:500],  # Truncate
        "code_patch": code_patch,
        "score": score,
        "success": success,
        "timestamp": datetime.utcnow().isoformat()
    }
    
    trace_path = trace_dir / f"{rollout_id}.json"
    trace_path.write_text(json.dumps(trace, indent=2))


def run_copro(
    repo_root: Path,
    skill_name: str,
    category: str,
    iterations: int,
    output_dir: Path,
    tech_stack: str,
    gemini_binary: str,
    use_mock: bool = False,
    verbose: bool = False
):
    """Run COPRO optimization loop."""
    timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    
    # Load skill
    skill_dir = repo_root / "skills" / skill_name
    frontmatter, baseline_instruction, target_path = load_skill(skill_dir)
    print(f"[INFO] Loaded skill: {target_path}")
    
    # Load stories
    stories_dir = repo_root / "stories"
    story_paths = load_stories(stories_dir, category)
    if not story_paths:
        print(f"[ERROR] No stories found in {stories_dir / category}")
        return
    print(f"[INFO] Loaded {len(story_paths)} stories")
    
    # Load examples
    examples_dir = repo_root / "golden-examples"
    examples = load_examples_from_dir(examples_dir, category)
    print(f"[INFO] Loaded {len(examples)} golden examples")
    
    # Initialize LM
    if use_mock:
        lm = MockReflectionLM()
        print("[INFO] Using MockReflectionLM")
    elif os.environ.get("GEMINI_API_KEY"):
        # Use DSPy's native LiteLLM integration
        model = os.environ.get("GEMINI_MODEL", "gemini/gemini-2.0-flash")
        try:
            lm = dspy.LM(model)
            print(f"[INFO] Using Gemini API via LiteLLM: {model}")
        except Exception as e:
            print(f"[ERROR] Failed to init LiteLLM: {e}")
            print("[INFO] Falling back to MockReflectionLM")
            lm = MockReflectionLM()
    else:
        lm = CLIReflectionLM(binary_path=gemini_binary)
        print(f"[INFO] Using CLIReflectionLM via '{gemini_binary}'")
    
    dspy.settings.configure(lm=lm)
    
    # Create training examples
    trainset = []
    for story_path in story_paths:
        content = story_path.read_text()
        example = dspy.Example(
            story_context=content,
            tech_stack=tech_stack,
            story_path=str(story_path)
        ).with_inputs("story_context", "tech_stack")
        trainset.append(example)
    
    # Initialize adapter and metric
    adapter = DistillationAdapter(
        gemini_binary=gemini_binary,
        repo_root=repo_root,
        base_instruction=baseline_instruction,
        demos=[ex.full_content for ex in examples[:3]] if examples else []
    )
    
    metric = TrainingMetric(repo_root=repo_root)
    
    # Trace directory
    trace_dir = output_dir / "traces" / f"copro_{timestamp}"
    
    # Run optimization
    print(f"\n{'='*60}")
    print(f" COPRO Optimization: {iterations} iterations")
    print(f"{'='*60}\n")
    
    current_instruction = baseline_instruction
    best_score = 0.0
    best_instruction = baseline_instruction
    
    for i in range(iterations):
        print(f"\n[Iteration {i+1}/{iterations}]")
        
        # Select random story
        import random
        example = random.choice(trainset)
        story_path = example.story_path
        
        # Run adapter
        adapter.base_instruction = current_instruction
        prediction = adapter.forward(
            story_context=example.story_context,
            tech_stack=example.tech_stack
        )
        
        # Evaluate
        score = metric(example, prediction)
        score_value = float(score.value) if hasattr(score, 'value') else float(score)
        
        print(f"  Story: {Path(story_path).name}")
        print(f"  Score: {score_value:.3f}")
        
        if verbose and hasattr(score, 'feedback'):
            print(f"  Feedback: {score.feedback[:100]}...")
        
        # Save trace
        rollout_id = f"iter_{i+1:03d}"
        save_trace(
            trace_dir=trace_dir,
            rollout_id=rollout_id,
            story_path=story_path,
            instruction=current_instruction[:500],
            code_patch=prediction.code_patch[:2000] if prediction.code_patch else "",
            score=score_value,
            success=score_value > 0.5
        )
        
        # Update best
        if score_value > best_score:
            best_score = score_value
            best_instruction = current_instruction
            print(f"  ✓ New best score: {best_score:.3f}")
        
        # Reflect and mutate instruction
        if score_value < 0.8:  # Only mutate if not perfect
            reflection_prompt = f"""
You are improving an AI coding assistant's instructions.

Current Instruction:
{current_instruction[:1000]}

Last Task Result:
- Score: {score_value:.2f}
- Feedback: {score.feedback if hasattr(score, 'feedback') else 'N/A'}

Propose an improved instruction that addresses the feedback.
Output ONLY the improved instruction text, no explanation.
"""
            try:
                response = lm(reflection_prompt)
                if response and response[0]:
                    new_instruction = response[0].strip()
                    if len(new_instruction) > 100:  # Sanity check
                        current_instruction = new_instruction
                        print(f"  → Instruction mutated ({len(new_instruction)} chars)")
            except Exception as e:
                print(f"  [WARN] Reflection failed: {e}")
    
    # Save final result
    print(f"\n{'='*60}")
    print(f" Optimization Complete")
    print(f"{'='*60}")
    print(f"  Best Score: {best_score:.3f}")
    print(f"  Traces: {trace_dir}")
    
    save_skill(
        target_path=target_path,
        frontmatter=frontmatter,
        instruction=best_instruction,
        baseline=baseline_instruction,
        output_dir=output_dir,
        timestamp=timestamp
    )
    
    print(f"  Skill saved: {target_path}")


def main():
    parser = argparse.ArgumentParser(description="COPRO Skill Optimizer")
    parser.add_argument("--skill", "-s", required=True, help="Skill name")
    parser.add_argument("--category", "-c", required=True, help="Story category")
    parser.add_argument("--iterations", "-n", type=int, default=10, help="Number of iterations")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root")
    parser.add_argument("--output-dir", type=Path, default=Path(".dspy_cache"), help="Output directory")
    parser.add_argument("--tech-stack", default="Python 3.10+, PyTorch, Unsloth", help="Tech stack")
    parser.add_argument("--gemini-binary", default="gemini", help="Gemini CLI path")
    parser.add_argument("--mock", action="store_true", help="Use mock LM (no API calls)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--dry-run", action="store_true", help="Show config without running")
    
    args = parser.parse_args()
    
    # Determine repo root
    if args.repo_root:
        repo_root = args.repo_root.resolve()
    else:
        repo_root = Path(__file__).parent.parent
    
    if args.dry_run:
        print("\n" + "="*60)
        print(" COPRO DRY-RUN")
        print("="*60)
        print(f"  Skill: {args.skill}")
        print(f"  Category: {args.category}")
        print(f"  Iterations: {args.iterations}")
        print(f"  Repo Root: {repo_root}")
        print(f"  Mock LM: {args.mock}")
        
        stories = load_stories(repo_root / "stories", args.category)
        print(f"  Stories: {len(stories)}")
        
        examples = load_examples_from_dir(repo_root / "golden-examples", args.category)
        print(f"  Examples: {len(examples)}")
        
        print("\n  Ready to run. Remove --dry-run to execute.")
        print("="*60 + "\n")
        return
    
    run_copro(
        repo_root=repo_root,
        skill_name=args.skill,
        category=args.category,
        iterations=args.iterations,
        output_dir=args.output_dir.resolve(),
        tech_stack=args.tech_stack,
        gemini_binary=args.gemini_binary,
        use_mock=args.mock,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()
