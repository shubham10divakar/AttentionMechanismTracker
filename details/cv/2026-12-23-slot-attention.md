# Slot Attention

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

A few slots compete to explain the image. Because each pixel's weight is shared among slots, slots tend to settle on different objects.

![Slot Attention](images/slot-attention.svg)

## Paper

| | |
|---|---|
| Title | [Object-Centric Learning with Slot Attention](https://arxiv.org/abs/2006.15055) |
| Authors | Francesco Locatello et al. |
| Published | NeurIPS 2020 |

## The math

```math
M = \frac{1}{\sqrt{D}} \, k(x) \, q(s)^T \in \mathbb{R}^{N \times S}, \qquad A = \text{softmax}_{\text{slots}} ( M )
```

```math
W_{ij} = \frac{ A_{ij} }{ \sum_{l=1}^{N} A_{lj} }, \qquad u = W^T v(x)
```

```math
s \leftarrow \text{GRU}( s, u ), \qquad s \leftarrow s + \text{MLP}( \text{LN}(s) )
```

**Reading it:** S is the number of slots. These steps repeat T times (often 3) with the *same* weights. Slots are drawn from a Gaussian with a learned mean and spread, so the number of slots can change at test time. Slots and inputs are layer-normalised before the projections. A tiny constant is added to A for stability.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: slots; K and V: image features |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax over slots (the queries), then a weighted mean over pixels |
| 4. Which tokens can interact? | Every slot sees every pixel |
| 5. What does it cost? | O(T N S) for T rounds |

![Which tokens can interact](../patterns/i-slots.svg)

## Where is core attention here?

**Partly: one step is changed.** Core attention with the softmax turned the other way: queries compete for each input. It is also a true loop with tied weights.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def slot_step(slots, k, v, to_q, eps=1e-8):
    """slots: B x S x d. k, v: B x N x d."""
    scores = k @ to_q(slots).transpose(1, 2) / k.shape[-1] ** 0.5   # B x N x S
    attn = scores.softmax(dim=-1) + eps                             # slots compete
    weights = attn / attn.sum(dim=1, keepdim=True)
    return weights.transpose(1, 2) @ v                              # B x S x d
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Results from the paper

With 3 training rounds, using more rounds at test time (up to 7) generally improved property prediction, most of all in crowded scenes. Position accuracy sometimes got worse, so the gain is not guaranteed.

**A lesson about looping:** extra rounds help here because the slots compete, and each round refines how pixels are shared out. An ordinary self-attention loop has no such competition.

## Strengths and weaknesses

**Strengths**
- Finds objects without labels.
- A clear case where looping helps, because the slots refine a shared solution.

**Weaknesses**
- The number of slots must be chosen.
- Struggles on complex real images without extra help.

*The equations and reported results on this page were checked against the paper on 2026-12-24.*
