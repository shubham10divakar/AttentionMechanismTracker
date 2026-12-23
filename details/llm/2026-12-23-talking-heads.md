# Talking-Heads

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Heads normally work alone until the end. Here they exchange information just before and just after the softmax.

![Talking-Heads](images/talking-heads.svg)

## Paper

| | |
|---|---|
| Title | [Talking-Heads Attention](https://arxiv.org/abs/2003.02436) |
| Authors | Noam Shazeer, Zhenzhong Lan, Youlong Cheng, Nan Ding, Le Hou |
| Published | arXiv, 2020 |

## The math

```math
J = \frac{Q K^T}{\sqrt{d_h}} \in \mathbb{R}^{h \times n \times n}
```

```math
A = \text{softmax} ( P_{pre} \cdot J ), \qquad \tilde{A} = P_{post} \cdot A, \qquad Y = \tilde{A} V
```

**Reading it:** $`P_{pre}`$ and $`P_{post}`$ are h × h matrices that mix the head dimension. If both are the identity, this is ordinary multi-head attention.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: one per head, as usual |
| 2. How is similarity scored? | Scaled dot product, then a mix across heads |
| 3. How are the scores normalised? | Softmax, then another mix across heads |
| 4. Which tokens can interact? | All tokens |
| 5. What does it cost? | O(n²), plus O(h² n²) for the mixing |

![Which tokens can interact](../patterns/full.svg)

## Where is core attention here?

**Yes, it is there.** Core attention is fully present, with two small head-mixing matrices around the softmax.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
class TalkingHeads(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.pre = nn.Parameter(torch.eye(heads))    # identity = ordinary attention
        self.post = nn.Parameter(torch.eye(heads))

    def forward(self, q, k, v):                      # each B x h x N x d
        scores = (q @ k.transpose(-2, -1)) / q.shape[-1] ** 0.5
        scores = torch.einsum("gh,bhij->bgij", self.pre, scores)
        weights = torch.einsum("gh,bhij->bgij", self.post, scores.softmax(-1))
        return weights @ v
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Very few extra weights.
- Useful when single heads are weak.

**Weaknesses**
- Mixing n × n maps is slow and blocks fast attention kernels.
- After mixing, a head's map no longer belongs to one head, which complicates per-head analysis.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
