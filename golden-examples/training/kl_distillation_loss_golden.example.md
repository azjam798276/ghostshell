---
id: "kl_distillation_loss_golden"
source_url: "https://github.com/yoshitomo-matsubara/torchdistill"
source_repo: "yoshitomo-matsubara/torchdistill"
repo_stars: 1900
tags: ["training", "distillation", "kl-divergence", "pytorch", "loss"]
---

## Problem
Implement knowledge distillation loss with temperature scaling for teacher-student training.
- KL divergence for logit alignment
- Temperature scaling for soft targets
- Hybrid loss combining distillation + task loss
- Proper handling of padding tokens

## Solution
```python
# path: scripts/distillation_loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class DistillationLoss(nn.Module):
    """Knowledge distillation loss with temperature scaling."""
    
    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 0.7,
        reduction: str = "batchmean"
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha  # Weight for distillation vs task loss
        self.reduction = reduction
        
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            student_logits: [batch, seq_len, vocab_size]
            teacher_logits: [batch, seq_len, vocab_size]
            labels: [batch, seq_len] for task loss
            
        Returns:
            Dict with 'loss', 'distill_loss', 'task_loss'
        """
        # Temperature-scaled softmax for distillation
        student_probs = F.log_softmax(
            student_logits / self.temperature, dim=-1
        )
        teacher_probs = F.softmax(
            teacher_logits / self.temperature, dim=-1
        )
        
        # KL divergence (forward direction: teacher -> student)
        distill_loss = F.kl_div(
            student_probs,
            teacher_probs,
            reduction=self.reduction,
            log_target=False
        ) * (self.temperature ** 2)  # Scale back by T^2
        
        # Optional task loss (cross-entropy with labels)
        task_loss = torch.tensor(0.0, device=student_logits.device)
        if labels is not None:
            task_loss = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,  # Ignore padding
            )
        
        # Combined loss
        loss = self.alpha * distill_loss + (1 - self.alpha) * task_loss
        
        return {
            "loss": loss,
            "distill_loss": distill_loss.detach(),
            "task_loss": task_loss.detach(),
        }


# Usage in training loop
criterion = DistillationLoss(temperature=4.0, alpha=0.7)

for batch in dataloader:
    input_ids, labels = batch['input_ids'], batch['labels']
    
    # Get logits from both models
    with torch.no_grad():
        teacher_logits = teacher_model(input_ids).logits
    
    student_logits = student_model(input_ids).logits
    
    # Compute distillation loss
    losses = criterion(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels
    )
    
    losses['loss'].backward()
    optimizer.step()
    optimizer.zero_grad()
```

## Key Techniques
- **Temperature scaling**: `T=4.0` softens distributions for dark knowledge transfer
- **KL divergence direction**: Student log-probs vs teacher probs with `log_target=False`
- **T² correction**: Multiply by `temperature^2` to maintain gradient magnitude
- **Hybrid loss**: α=0.7 for distillation, (1-α)=0.3 for task loss
- **Ignore padding**: `-100` index prevents loss on padding tokens
