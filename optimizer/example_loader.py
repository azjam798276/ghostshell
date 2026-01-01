#!/usr/bin/env python3
"""
Example Loader: Loads golden examples for fewshot learning.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import re


@dataclass
class GoldenExample:
    """A golden example for fewshot learning."""
    id: str
    source_story: str
    tags: List[str]
    problem: str
    solution: str
    key_techniques: List[str]
    full_content: str
    path: Path


def parse_frontmatter(content: str) -> dict:
    """Parse YAML frontmatter from markdown."""
    if not content.startswith('---'):
        return {}
    
    parts = content.split('---', 2)
    if len(parts) < 3:
        return {}
    
    frontmatter = {}
    for line in parts[1].strip().split('\n'):
        if ':' in line:
            key, value = line.split(':', 1)
            key = key.strip()
            value = value.strip().strip('"\'')
            
            # Handle arrays
            if value.startswith('[') and value.endswith(']'):
                value = [v.strip().strip('"\'') for v in value[1:-1].split(',')]
            
            frontmatter[key] = value
    
    return frontmatter


def parse_example(path: Path) -> Optional[GoldenExample]:
    """Parse a golden example markdown file."""
    try:
        content = path.read_text()
    except Exception:
        return None
    
    frontmatter = parse_frontmatter(content)
    
    # Extract sections
    problem_match = re.search(r'## Problem\n(.*?)(?=## Solution|$)', content, re.DOTALL)
    solution_match = re.search(r'## Solution\n(.*?)(?=## Key Techniques|$)', content, re.DOTALL)
    techniques_match = re.search(r'## Key Techniques\n(.*?)$', content, re.DOTALL)
    
    problem = problem_match.group(1).strip() if problem_match else ""
    solution = solution_match.group(1).strip() if solution_match else ""
    
    # Parse techniques list
    techniques = []
    if techniques_match:
        for line in techniques_match.group(1).strip().split('\n'):
            line = line.strip()
            if line.startswith('- '):
                techniques.append(line[2:])
    
    return GoldenExample(
        id=frontmatter.get('id', path.stem),
        source_story=frontmatter.get('source_story', ''),
        tags=frontmatter.get('tags', []),
        problem=problem,
        solution=solution,
        key_techniques=techniques,
        full_content=content,
        path=path
    )


def load_examples_from_dir(
    examples_dir: Path,
    category: Optional[str] = None
) -> List[GoldenExample]:
    """
    Load golden examples from directory.
    
    Args:
        examples_dir: Root golden-examples directory
        category: Optional category filter (training, inference, etc.)
        
    Returns:
        List of parsed GoldenExample objects
    """
    examples = []
    
    if category:
        search_dirs = [examples_dir / category]
    else:
        search_dirs = [d for d in examples_dir.iterdir() if d.is_dir()]
    
    for dir_path in search_dirs:
        if not dir_path.exists():
            continue
        
        for example_path in dir_path.glob("*.example.md"):
            example = parse_example(example_path)
            if example:
                examples.append(example)
    
    return examples


def filter_examples_by_tags(
    examples: List[GoldenExample],
    required_tags: List[str]
) -> List[GoldenExample]:
    """Filter examples that have all required tags."""
    return [
        ex for ex in examples
        if all(tag in ex.tags for tag in required_tags)
    ]


def load_story_example_pairs(
    stories_dir: Path,
    examples_dir: Path,
    category: str
) -> List[tuple]:
    """
    Load story-example pairs for training.
    
    Returns list of (story_content, example) tuples.
    """
    examples = load_examples_from_dir(examples_dir, category)
    
    # Build example lookup by source story
    example_map = {}
    for ex in examples:
        if ex.source_story:
            story_name = Path(ex.source_story).name
            example_map[story_name] = ex
    
    pairs = []
    story_dir = stories_dir / category
    
    if story_dir.exists():
        for story_path in story_dir.glob("*.story.md"):
            story_content = story_path.read_text()
            example = example_map.get(story_path.name)
            if example:
                pairs.append((story_content, example))
    
    return pairs
