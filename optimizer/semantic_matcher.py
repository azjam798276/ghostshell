#!/usr/bin/env python3
"""
Semantic Matcher: Embedding-based example selection for fewshot learning.

Uses sentence-transformers to find the most relevant golden examples
for a given story context.
"""

from pathlib import Path
from typing import List, Optional, Tuple

# Optional dependency
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


def is_available() -> bool:
    """Check if semantic matching is available."""
    return HAS_SENTENCE_TRANSFORMERS


class SemanticMatcher:
    """
    Embedding-based example matcher for fewshot selection.
    
    Uses sentence-transformers to encode examples and queries,
    then returns top-k most similar examples.
    """
    
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    
    def __init__(
        self,
        examples: List = None,
        examples_dir: Optional[Path] = None,
        model_name: str = None
    ):
        """
        Initialize matcher with examples.
        
        Args:
            examples: List of example objects with story_context attribute
            examples_dir: Optional, directory to load examples from
            model_name: Sentence transformer model name
        """
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers required for semantic matching. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model = SentenceTransformer(model_name or self.DEFAULT_MODEL)
        self.examples = examples or []
        self.embeddings = None
        
        if self.examples:
            self._build_index()
    
    def _build_index(self):
        """Build embedding index for examples."""
        texts = []
        for ex in self.examples:
            # Extract text for embedding
            if hasattr(ex, 'story_context'):
                texts.append(ex.story_context[:2000])  # Truncate for efficiency
            elif hasattr(ex, 'problem'):
                texts.append(ex.problem[:2000])
            elif isinstance(ex, dict):
                texts.append(str(ex.get('story_context', ex.get('problem', '')))[:2000])
            else:
                texts.append(str(ex)[:2000])
        
        if texts:
            self.embeddings = self.model.encode(texts, show_progress_bar=False)
    
    def match(
        self,
        query: str,
        top_k: int = 3
    ) -> List[Tuple]:
        """
        Find most similar examples to query.
        
        Args:
            query: Query text (story context)
            top_k: Number of examples to return
            
        Returns:
            List of (example, similarity_score) tuples
        """
        if not self.examples or self.embeddings is None:
            return []
        
        # Encode query
        query_embedding = self.model.encode([query[:2000]], show_progress_bar=False)[0]
        
        # Compute cosine similarities
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append((self.examples[idx], float(similarities[idx])))
        
        return results
    
    def add_example(self, example):
        """Add new example to index."""
        self.examples.append(example)
        self._build_index()  # Rebuild (could be optimized for incremental)


def match_examples(
    query: str,
    examples: List,
    top_k: int = 3,
    model_name: str = None
) -> List[Tuple]:
    """
    Convenience function for one-off matching.
    
    Args:
        query: Query text
        examples: List of examples
        top_k: Number to return
        model_name: Optional model name
        
    Returns:
        List of (example, score) tuples
    """
    if not is_available():
        # Fallback: return first k examples
        return [(ex, 0.5) for ex in examples[:top_k]]
    
    matcher = SemanticMatcher(examples=examples, model_name=model_name)
    return matcher.match(query, top_k=top_k)
