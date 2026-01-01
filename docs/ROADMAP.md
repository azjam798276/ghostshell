# Pocket Ghostshell: DSPy Optimization Roadmap

## Overview

This roadmap outlines the phases for implementing DSPy-based skill optimization for the Pocket Ghostshell distillation pipeline. Each phase builds on the previous, progressively enabling:
1. **Fewshot Learning** - Golden examples for in-context learning
2. **Retrospective Optimization** - COPRO/GEPA-based skill refinement
3. **End-to-End Validation** - Metric-driven training loop verification

---

## Phase 1: Foundation & Stories (Week 1)

### Objectives
- [x] Create skill personas for distillation domain
- [ ] Define story categories matching pipeline phases
- [ ] Write foundational stories (3-5 per category)

### Categories
| Category | Focus | Skills |
|----------|-------|--------|
| `training` | CoT extraction, Unsloth training | backend-engineer, ml-engineer |
| `inference` | ExLlamaV3 loading, KV cache | inference-engineer, quantization-engineer |
| `infrastructure` | Cloud provisioning, Docker | devops-engineer, devops-platform |
| `evaluation` | Benchmarks, quality metrics | qa1, test-engineer |
| `data` | Dataset curation, prompt design | story-curator, product-manager |

### Exit Criteria
- [ ] 15+ stories across 5 categories
- [ ] Stories have acceptance criteria with measurable outcomes
- [ ] YAML frontmatter with difficulty, tags, tech_stack

---

## Phase 2: Golden Examples (Week 2)

### Objectives
- [ ] Create golden examples for each story category
- [ ] Implement example loader for fewshot selection
- [ ] Validate example-story pairing

### Example Structure
```
golden-examples/
├── training/           # CoT, Unsloth, LoRA examples
├── inference/          # ExLlamaV3, quantization examples
├── infrastructure/     # Docker, cloud setup examples
├── evaluation/         # Benchmark, test examples
└── data/               # Dataset curation examples
```

### Format
```markdown
---
id: "example_id"
source_story: "path/to/story.md"
tags: ["training", "unsloth", "lora"]
---
## Problem
[Clear problem statement]

## Solution
[Code/configuration with comments]

## Key Techniques
- Technique 1
- Technique 2
```

### Exit Criteria
- [ ] 3+ golden examples per category (15+ total)
- [ ] Example loader returns top-k examples for fewshot
- [ ] Examples compile/run successfully

---

## Phase 3: Optimizer Module (Week 3)

### Objectives
- [ ] Implement distillation adapter (`distillation_adapter.py`)
- [ ] Create training metric (`training_metric.py`)
- [ ] Build CLI entry point (`optimize.py`)

### Components
| Component | Purpose | Input | Output |
|-----------|---------|-------|--------|
| `DistillationAdapter` | Execute skill against story | Story, Skill | Code patch |
| `TrainingMetric` | Evaluate output quality | Prediction | Score (0-1) |
| `ExampleLoader` | Select fewshot demos | Category | Examples |

### Adapter Integration
```python
# optimizer/distillation_adapter.py
class DistillationAdapter(dspy.Module):
    def forward(self, story_context, tech_stack):
        # 1. Load fewshot examples
        # 2. Execute Gemini CLI with skill + demos
        # 3. Parse code output
        return dspy.Prediction(code_patch=...)
```

### Exit Criteria
- [ ] Adapter successfully invokes Gemini CLI
- [ ] Metric parses training script outputs
- [ ] CLI supports `--dry-run` validation

---

## Phase 4: Retrospective Optimization (Week 4)

### Objectives
- [ ] Implement COPRO optimizer integration
- [ ] Enable skill instruction mutation
- [ ] Track optimization traces

### Optimization Loop
```mermaid
flowchart LR
    S[Story] --> A[Adapter]
    A --> P[Prediction]
    P --> M[Metric]
    M --> R[Reflection]
    R --> |Mutate| SK[SKILL.md]
    SK --> A
```

### Key Files
- `optimizer/reflection_lm.py` - Gemini-based instruction reflector
- `optimizer/copro_runner.py` - COPRO optimization loop
- `skills/*/adapter.md` - Optimized skill instructions

### Exit Criteria
- [ ] COPRO runs 10+ iterations without crash
- [ ] Skill instructions improve based on feedback
- [ ] Traces logged to `.dspy_cache/traces/`

---

## Phase 5: Semantic Matching & Registry (Week 5)

### Objectives
- [ ] Implement semantic example matching
- [ ] Build example registry with versioning
- [ ] Enable cross-category example selection

### Semantic Matcher
```python
# optimizer/semantic_matcher.py
def find_similar_examples(query: str, top_k: int = 3) -> List[Example]:
    # Embed query
    # Search example embeddings
    # Return top-k by similarity
```

### Registry
- Version tracked examples
- Quality scores per example
- Pareto frontier tracking

### Exit Criteria
- [ ] Semantic matcher outperforms random selection
- [ ] Registry stores 50+ examples
- [ ] Examples have quality metadata

---

## Phase 6: Full Validation Loop (Week 6)

### Objectives
- [ ] End-to-end optimization on real training scripts
- [ ] Measure pass rate improvement
- [ ] Generate optimization report

### Validation Matrix
| Skill | Category | Stories | Target Pass Rate |
|-------|----------|---------|------------------|
| backend-engineer | training | 5 | >70% |
| ml-engineer | training | 5 | >70% |
| inference-engineer | inference | 5 | >70% |
| quantization-engineer | inference | 5 | >70% |
| devops-engineer | infrastructure | 5 | >70% |

### Success Metrics
| Metric | Baseline | Target |
|--------|----------|--------|
| Pass Rate | 40% | >60% |
| Skill Improvement | 0 | +20% |
| Fewshot Boost | N/A | +15% |

### Exit Criteria
- [ ] Pass rate >60% across all skills
- [ ] Optimization report generated
- [ ] Walkthrough documentation complete

---

## Directory Structure

```
ghostshell/
├── docs/
│   ├── PRD.md
│   ├── ADD.md
│   ├── TDD.md
│   └── ROADMAP.md           # This file
├── skills/                   # 18 personas (Phase 1 ✓)
│   ├── backend-engineer/
│   ├── ml-engineer/
│   ├── inference-engineer/
│   └── ...
├── stories/                  # Training stories (Phase 1)
│   ├── training/
│   ├── inference/
│   ├── infrastructure/
│   ├── evaluation/
│   └── data/
├── golden-examples/          # Fewshot examples (Phase 2)
│   ├── training/
│   ├── inference/
│   ├── infrastructure/
│   ├── evaluation/
│   └── data/
├── optimizer/                # Python optimizer (Phase 3)
│   ├── __init__.py
│   ├── optimize.py
│   ├── distillation_adapter.py
│   ├── training_metric.py
│   ├── example_loader.py
│   └── requirements.txt
└── optimization_results/     # Output traces
```

---

## Quick Start

```bash
# Phase 1: Validate setup
python -m optimizer.optimize --skill backend-engineer --category training --dry-run

# Phase 3: Run optimization
python -m optimizer.optimize --skill ml-engineer --category training --rollouts 10

# Phase 4: Run COPRO
python -m optimizer.copro_runner --skill backend-engineer --iterations 50
```

---

## References
- [PRD.md](file:///home/kasm-user/workspace/dspy/ghostshell/docs/PRD.md)
- [ADD.md](file:///home/kasm-user/workspace/dspy/ghostshell/docs/ADD.md)
- [TDD.md](file:///home/kasm-user/workspace/dspy/ghostshell/docs/TDD.md)
