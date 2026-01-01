---
id: "minhash_deduplication_golden"
source_url: "https://github.com/ise-uiuc/magicoder/blob/main/src/magicoder/minhash_deduplication.py"
source_repo: "ise-uiuc/magicoder"
repo_stars: 1900
tags: ["data", "deduplication", "minhash", "lsh", "datasketch"]
---

## Problem
Deduplicate large JSONL datasets using MinHash LSH to remove near-duplicates.
- Handle large datasets without loading everything into memory
- Use MinHash with LSH bands for efficient similarity search
- Cluster duplicates and keep only one representative
- Support streaming processing

## Solution
```python
# path: scripts/deduplicate_data.py
from datasketch import MinHash
from collections import defaultdict
from typing import List, Tuple, Dict
import numpy as np
import datasets
from tqdm import tqdm
import os

# Constants for MinHash
MERSENNE_PRIME = (1 << 61) - 1
MAX_HASH = (1 << 32) - 1
PERMUTATIONS = np.array([
    (np.random.randint(1, MAX_HASH, dtype=np.uint64), np.random.randint(0, MAX_HASH, dtype=np.uint64))
    for _ in range(256)
], dtype=np.uint64).T

class UnionFind:
    """Union-Find for clustering duplicates."""
    def __init__(self):
        self.parent: Dict[int, int] = {}
    
    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x, y):
        px = self.find(x)
        py = self.find(y)
        self.parent[px] = self.parent[py] = min(px, py)

def optimal_param(threshold: float, num_perm: int):
    """Compute optimal LSH bands/rows."""
    min_error = float("inf")
    opt = (0, 0)
    for b in range(1, num_perm + 1):
        max_r = int(num_perm / b)
        for r in range(1, max_r + 1):
            fp = 1 - (1 - threshold ** r) ** b
            fn = 1 - (1 - (1 - threshold ** r) ** b)
            error = fp * 0.5 + fn * 0.5
            if error < min_error:
                min_error = error
                opt = (b, r)
    return opt

def ngrams(sequence: List[str], n: int, min_len: int = 5):
    """Generate n-grams."""
    if len(sequence) < min_len:
        return []
    return [tuple(sequence[i:i+n]) for i in range(len(sequence)-n+1)]

def sha1_hash32(data):
    """32-bit hash function."""
    import hashlib
    return int.from_bytes(hashlib.sha1(data).digest()[:4], 'little')

def embed_func(data: dict, idx: int, *, num_perm: int, columns: list[str],
               ngram_size: int, hashranges: List[Tuple], permutations: np.ndarray):
    """Compute MinHash signature for document."""
    content = "\n\n".join(data[col] for col in columns if col in data and data[col])
    
    # Generate n-grams
    tokens = {" ".join(t) for t in ngrams(content.split(), ngram_size)}
    if not tokens:
        return {"__signatures__": [], "__id__": idx}
        
    hv = np.array([sha1_hash32(token.encode("utf-8")) for token in tokens], dtype=np.uint64)
    
    # MinHash with permutations
    a, b = permutations
    # Vectorized MinHash computation
    phv = np.bitwise_and(((hv * a.reshape(-1, 1)) + b.reshape(-1, 1)) % MERSENNE_PRIME, MAX_HASH)
    hashvalues = phv.min(axis=1)
    
    # Create LSH bands
    Hs = [bytes(hashvalues[start:end].byteswap().data) 
          for start, end in hashranges]
    return {"__signatures__": Hs, "__id__": idx}

def deduplicate_dataset(input_file: str, output_file: str, threshold: float = 0.7):
    # Main deduplication
    B, R = optimal_param(threshold=threshold, num_perm=256)
    HASH_RANGES = [(i * R, (i + 1) * R) for i in range(B)]
    HASH_TABLES = [defaultdict(set) for _ in range(B)]

    # Load dataset
    ds = datasets.load_dataset("json", data_files=input_file, split="train")

    # Generate MinHash signatures (parallel)
    embedded = ds.map(
        function=embed_func,
        fn_kwargs={"num_perm": 256, "hashranges": HASH_RANGES,
                   "ngram_size": 5, "permutations": PERMUTATIONS,
                   "columns": ["instruction", "output"]},
        num_proc=os.cpu_count(),
        with_indices=True,
    )

    # Cluster duplicates with LSH
    uf = UnionFind()
    print("Clustering duplicates...")
    for i in tqdm(range(0, len(embedded), 10000)):
        batch = embedded[i:i+10000]
        for key, Hs in zip(batch["__id__"], batch["__signatures__"]):
            if not Hs: continue
            for H, hashtable in zip(Hs, HASH_TABLES):
                hashtable[H].add(key)

    for table in HASH_TABLES:
        for cluster in table.values():
            if len(cluster) <= 1:
                continue
            idx = min(cluster)
            for x in cluster:
                uf.union(x, idx)

    # Filter: keep only cluster representatives
    final_data = ds.filter(
        lambda record, idx: uf.find(idx) == idx,
        with_indices=True,
        num_proc=os.cpu_count(),
    )
    
    final_data.to_json(output_file)
    print(f"Deduplication complete: {len(ds)} -> {len(final_data)} records")

if __name__ == "__main__":
    deduplicate_dataset("data.jsonl", "data_dedup.jsonl")
```

## Key Techniques
- **MinHash with LSH bands**: Uses optimal band/row calculation to minimize false negatives/positives
- **Streaming processing**: Uses `datasets` library to map over large files without full memory loading
- **Union-Find clustering**: Efficiently groups transitive duplicates (A=B, B=C -> A=C)
- **N-gram shingling**: Robust to minor text variations by using 5-grams
- **Vectorized Hashing**: Uses numpy for fast vectorized MinHash signature computation
