# Sparsemax

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Softmax never gives an exact zero. Sparsemax can, so irrelevant tokens are truly ignored.

![Sparsemax](images/sparsemax.svg)

## Paper

| | |
|---|---|
| Title | [From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification](https://arxiv.org/abs/1602.02068) |
| Authors | André F. T. Martins, Ramón F. Astudillo |
| Published | ICML 2016 |

## The math

```math
\text{sparsemax}(z) = \arg\min_{p \in \Delta} \; \lVert p - z \rVert^2
```

```math
\text{sparsemax}_i(z) = \max ( z_i - \tau(z), \; 0 ), \qquad \text{with } \tau \text{ chosen so that } \sum_i p_i = 1
```

**Reading it:** $`\Delta`$ is the set of probability vectors, so this finds the closest one to the scores z. Example: z = (2, 1.5, 0) gives $`\tau = 1.25`$ and p = (0.75, 0.25, 0).

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: unchanged |
| 2. How is similarity scored? | Unchanged, for example a scaled dot product |
| 3. How are the scores normalised? | Projection onto the probability simplex |
| 4. Which tokens can interact? | All allowed, but many get exactly zero |
| 5. What does it cost? | O(n²) scores, plus sorting each row |

![Which tokens can interact](../patterns/topk.svg)

## Where is core attention here?

**Partly: one step is changed.** Core attention with only the normalisation swapped.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def sparsemax(z):
    """Works on the last dimension."""
    s = z.sort(-1, descending=True).values
    total = s.cumsum(-1) - 1
    rank = torch.arange(1, z.shape[-1] + 1)
    size = (rank * s > total).sum(-1, keepdim=True)
    tau = total.gather(-1, size - 1) / size
    return (z - tau).clamp(min=0)
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Exact zeros make maps easier to read.
- Still differentiable almost everywhere.

**Weaknesses**
- Can become too sparse early in training.
- Tokens with zero weight get no gradient.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
