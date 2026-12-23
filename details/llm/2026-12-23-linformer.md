# Linformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Attention matrices are often close to low rank. Linformer squeezes the n keys and values into k learned mixtures.

![Linformer](images/linformer.svg)

## Paper

| | |
|---|---|
| Title | [Linformer: Self-Attention with Linear Complexity](https://arxiv.org/abs/2006.04768) |
| Authors | Sinong Wang et al. |
| Published | arXiv, 2020 |

## The math

```math
\text{head} = \text{softmax} \left( \frac{Q (E K)^T}{\sqrt{d}} \right) (F V), \qquad E, F \in \mathbb{R}^{k \times n}
```

**Reading it:** E and F mix along the sequence, not across features. The softmax is now n × k instead of n × n.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: tokens; K and V: k learned mixtures of tokens |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax over the k mixtures |
| 4. Which tokens can interact? | Every token, but only through the mixtures |
| 5. What does it cost? | O(nk) |

![Which tokens can interact](../patterns/lowrank.svg)

## Where is core attention here?

**Yes, it is there.** Core attention with a shortened key and value list.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
class Linformer(nn.Module):
    def __init__(self, n, k, d):
        super().__init__()
        self.E = nn.Linear(n, k, bias=False)   # mixes positions, not features
        self.F = nn.Linear(n, k, bias=False)

    def forward(self, q, key, v):              # each B x n x d
        key = self.E(key.transpose(1, 2)).transpose(1, 2)   # B x k x d
        v = self.F(v.transpose(1, 2)).transpose(1, 2)
        return ((q @ key.transpose(1, 2)) / q.shape[-1] ** 0.5).softmax(-1) @ v
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Simple and truly linear for fixed k.
- Works well for encoders.

**Weaknesses**
- E and F fix the maximum length.
- Mixing over positions breaks causal masking, so it does not suit text generation.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
