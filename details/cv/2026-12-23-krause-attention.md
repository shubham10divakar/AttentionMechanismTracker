# Krause Attention

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

In opinion models, people only listen to others whose views are close. Krause Attention lets tokens listen only to nearby tokens with similar features.

![Krause Attention](images/krause-attention.svg)

## Paper

| | |
|---|---|
| Title | [Krause Synchronization Transformers](https://arxiv.org/abs/2602.11534) |
| Authors | Jingkun Liu, Yisong Yue, Max Welling, Yue Song |
| Published | ICML 2026 |

## The math

```math
s_{ij} = \exp \left( - \frac{ \lVert q_i - k_j \rVert^2 }{ 2 \sigma^2 } \right)
```

```math
A_{ij} = \frac{ s_{ij} }{ \sum_{m \in N_k(i)} s_{im} }, \qquad j \in N_k(i)
```

**Reading it:** $`\sigma`$ is a learned width. $`N_k(i)`$ holds the k best scores within a local window around i.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the tokens |
| 2. How is similarity scored? | Distance passed through a bell curve, not a dot product |
| 3. How are the scores normalised? | Divide by the sum over the top-k neighbours |
| 4. Which tokens can interact? | The k most similar tokens in a local window |
| 5. What does it cost? | O(N W d) for window size W |

![Which tokens can interact](../patterns/local.svg)

## Where is core attention here?

**Partly: one step is changed.** Same roles and weighted average. The score is a distance, and normalisation is local.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def krause(q, k, v, sigma, neighbours, top):
    """q, k, v: N x d. neighbours: N x N boolean mask of the local window."""
    score = torch.exp(-torch.cdist(q, k) ** 2 / (2 * sigma ** 2)) * neighbours
    best = score.topk(top, dim=-1).indices
    keep = torch.zeros_like(score).scatter(-1, best, 1.0)
    score = score * keep
    return (score / score.sum(-1, keepdim=True).clamp(min=1e-9)) @ v
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Theory suggests less collapse to one point with depth, which matters for looped models.
- About 30% fewer operations in the paper.

**Weaknesses**
- The baselines look weak: ViT-B/16 at 72.19% is below ViT-S/16 at 74.04%.
- The top-k choice and window size are extra settings to tune.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
