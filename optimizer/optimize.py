#!/usr/bin/env python3
"""
Ghostshell Optimizer: Main CLI Entry Point

Runs DSPy optimization on distillation pipeline using the Gemini CLI.
Supports COPRO/GEPA optimizers and semantic example matching.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Optional

import dspy

from optimizer.distillation_adapter import DistillationAdapter
from optimizer.training_metric import TrainingMetric
from optimizer.example_loader import load_examples_from_dir
from optimizer.reflection_lm import CLIReflectionLM, MockReflectionLM


def load_skill(skill_path: Path) -> str:
    """Load SKILL.md content."""
    if not skill_path.exists():
        raise FileNotFoundError(f"Skill not found: {skill_path}")
    return skill_path.read_text()


def load_skill_with_adapter(repo_root: Path, skill_name: str) -> tuple[str, str, Path]:
    """Load skill, preferring adapter.md over SKILL.md."""
    skill_dir = repo_root / "skills" / skill_name
    adapter_path = skill_dir / "adapter.md"
    skill_path = skill_dir / "SKILL.md"
    
    if adapter_path.exists():
        return "", adapter_path.read_text(), adapter_path
    
    if skill_path.exists():
        content = skill_path.read_text()
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                return f"---{parts[1]}---\n", parts[2].strip(), skill_path
        return "", content, skill_path
    
    raise FileNotFoundError(f"Skill '{skill_name}' not found")


def load_stories(stories_dir: Path, category: Optional[str] = None) -> List[dict]:
    """Load stories from directory."""
    stories = []
    
    if category:
        search_dirs = [stories_dir / category]
    else:
        search_dirs = [d for d in stories_dir.iterdir() if d.is_dir()]
    
    for dir_path in search_dirs:
        if not dir_path.exists():
            continue
        for story_path in dir_path.glob("*.story.md"):
            stories.append({
                'path': story_path,
                'category': dir_path.name,
                'content': story_path.read_text()
            })
    
    return stories


def save_optimized_skill(
    frontmatter: str,
    instruction: str,
    baseline: str,
    target_path: Path,
    output_dir: Path,
    timestamp: str
):
    """Save optimized skill and generate diff."""
    import difflib
    
    # Save to skill file
    content = f"{frontmatter}\n{instruction}" if frontmatter else instruction
    target_path.write_text(content)
    
    # Save version
    versions_dir = output_dir / "skill_versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    version_path = versions_dir / f"{target_path.stem}_{timestamp}.md"
    version_path.write_text(content)
    
    # Generate diff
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


def run_optimization(
    skill_name: str,
    category: str,
    repo_root: Path,
    max_rollouts: int,
    output_dir: Path,
    gemini_binary: str = "gemini",
    use_copro: bool = False,
    use_semantic: bool = False,
    top_k: int = 3,
    use_mock: bool = False,
    verbose: bool = False
):
    """Run optimization loop for a skill."""
    timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    
    # Load skill
    frontmatter, skill_content, skill_path = load_skill_with_adapter(repo_root, skill_name)
    baseline_content = skill_content
    print(f"[INFO] Loaded skill: {skill_path}")
    
    # Load stories for category
    stories_dir = repo_root / "stories"
    stories = load_stories(stories_dir, category)
    
    if not stories:
        print(f"[ERROR] No stories found for category: {category}")
        return
    
    # Load golden examples
    examples_dir = repo_root / "golden-examples"
    examples = load_examples_from_dir(examples_dir, category)
    
    print(f"[INFO] Loaded {len(stories)} stories and {len(examples)} examples")
    
    # Initialize semantic matcher if requested
    semantic_matcher = None
    if use_semantic and examples:
        from optimizer.semantic_matcher import is_available, SemanticMatcher
        if is_available():
            print(f"[INFO] Initializing SemanticMatcher (top-{top_k})")
            semantic_matcher = SemanticMatcher(examples=examples)
        else:
            print("[WARN] Semantic matching unavailable (install sentence-transformers)")
    
    # Initialize LM for COPRO
    if use_copro:
        if use_mock:
            lm = MockReflectionLM()
            print("[INFO] Using MockReflectionLM")
        elif "GEMINI_API_KEY" in os.environ:
            lm = dspy.LM("gemini/gemini-2.0-flash")
            print("[INFO] Using Gemini API via LiteLLM")
        else:
            lm = CLIReflectionLM(binary_path=gemini_binary)
            print(f"[INFO] Using CLIReflectionLM via '{gemini_binary}'")
        dspy.settings.configure(lm=lm)
    
    # Initialize adapter
    demo_contents = [ex.full_content for ex in examples[:top_k]] if examples else []
    adapter = DistillationAdapter(
        gemini_binary=gemini_binary,
        repo_root=repo_root,
        base_instruction=skill_content,
        demos=demo_contents
    )
    
    # Initialize metric
    metric = TrainingMetric(repo_root=repo_root, sandbox_mode=True)
    
    # Create training examples
    trainset = []
    for story in stories:
        example = dspy.Example(
            story_context=story['content'],
            tech_stack="Python 3.10+, PyTorch, Unsloth, ExLlamaV3"
        ).with_inputs('story_context', 'tech_stack')
        trainset.append(example)
    
    # Run optimization
    print(f"\n{'='*60}")
    print(f" Optimization: {max_rollouts} rollouts")
    print(f" Skill: {skill_name} | Category: {category}")
    print(f" COPRO: {'Yes' if use_copro else 'No'} | Semantic: {'Yes' if use_semantic else 'No'}")
    print(f"{'='*60}\n")
    
    results = []
    best_score = 0.0
    best_instruction = skill_content
    
    for i, example in enumerate(trainset[:max_rollouts]):
        print(f"[{i+1}/{min(len(trainset), max_rollouts)}] Running rollout...")
        
        # Dynamic demo selection with semantic matcher
        if semantic_matcher:
            matched = semantic_matcher.match(example.story_context, top_k)
            adapter.demos = [ex.full_content for ex, _ in matched]
        
        # Execute adapter
        prediction = adapter.forward(
            story_context=example.story_context,
            tech_stack=example.tech_stack
        )
        
        # Evaluate
        score = metric(example, prediction)
        score_value = float(score.value) if hasattr(score, 'value') else float(score)
        
        result = {
            'rollout_id': i + 1,
            'score': score_value,
            'feedback': score.feedback if hasattr(score, 'feedback') else '',
            'code_generated': len(prediction.code_patch) > 0 if prediction.code_patch else False
        }
        results.append(result)
        
        if score_value > best_score:
            best_score = score_value
            best_instruction = adapter.base_instruction
        
        if verbose:
            print(f"  Score: {score_value:.3f}")
            if hasattr(score, 'feedback'):
                print(f"  Feedback: {score.feedback[:150]}...")
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"optimization_{skill_name}_{timestamp}.json"
    
    pass_rate = sum(1 for r in results if r['score'] > 0.5) / len(results) * 100 if results else 0
    
    summary = {
        'skill': skill_name,
        'category': category,
        'total_rollouts': len(results),
        'pass_rate': pass_rate,
        'best_score': best_score,
        'results': results
    }
    
    results_path.write_text(json.dumps(summary, indent=2))
    
    print(f"\n{'='*60}")
    print(f" Results")
    print(f"{'='*60}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Best Score: {best_score:.3f}")
    print(f"  Results: {results_path}")
    
    # Save optimized skill if improved
    if best_score > 0.5:
        save_optimized_skill(
            frontmatter=frontmatter,
            instruction=best_instruction,
            baseline=baseline_content,
            target_path=skill_path,
            output_dir=output_dir,
            timestamp=timestamp
        )
    
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Ghostshell Optimizer: DSPy optimization for distillation pipeline"
    )
    parser.add_argument("--skill", "-s", required=True, help="Skill name")
    parser.add_argument("--category", "-c", required=True,
                        choices=['training', 'inference', 'infrastructure', 'evaluation', 'data'],
                        help="Story category")
    parser.add_argument("--repo-root", "-r", type=Path, default=Path(__file__).parent.parent,
                        help="Repository root")
    parser.add_argument("--rollouts", "-n", type=int, default=10, help="Max rollouts")
    parser.add_argument("--output", "-o", type=Path, default=Path("optimization_results"),
                        help="Output directory")
    parser.add_argument("--gemini-binary", default="gemini", help="Gemini CLI path")
    parser.add_argument("--copro", action="store_true", help="Use COPRO optimizer")
    parser.add_argument("--semantic", action="store_true", help="Use semantic example matching")
    parser.add_argument("--top-k", type=int, default=3, help="Top-k examples for semantic matching")
    parser.add_argument("--mock", action="store_true", help="Use mock LM (no API calls)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--dry-run", action="store_true", help="Validate setup only")
    
    args = parser.parse_args()
    
    if args.dry_run:
        print("\n" + "="*60)
        print(" DRY-RUN: Configuration Preview")
        print("="*60)
        print(f"  Skill: {args.skill}")
        print(f"  Category: {args.category}")
        print(f"  COPRO: {args.copro}")
        print(f"  Semantic: {args.semantic} (top-{args.top_k})")
        
        try:
            _, content, path = load_skill_with_adapter(args.repo_root, args.skill)
            print(f"  ✓ Skill: {path} ({len(content)} chars)")
        except FileNotFoundError:
            print(f"  ✗ Skill not found: {args.skill}")
            sys.exit(1)
        
        stories = load_stories(args.repo_root / "stories", args.category)
        print(f"  ✓ Stories: {len(stories)}")
        
        examples = load_examples_from_dir(args.repo_root / "golden-examples", args.category)
        print(f"  ✓ Examples: {len(examples)}")
        
        if args.semantic:
            from optimizer.semantic_matcher import is_available
            print(f"  ✓ Semantic: {'Available' if is_available() else 'Unavailable'}")
        
        print("\n  Ready. Remove --dry-run to execute.")
        print("="*60 + "\n")
        return
    
    run_optimization(
        skill_name=args.skill,
        category=args.category,
        repo_root=args.repo_root,
        max_rollouts=args.rollouts,
        output_dir=args.output,
        gemini_binary=args.gemini_binary,
        use_copro=args.copro,
        use_semantic=args.semantic,
        top_k=args.top_k,
        use_mock=args.mock,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()

