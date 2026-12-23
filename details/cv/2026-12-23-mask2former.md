# Mask2Former

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

Each object query first guesses a mask, then attends only inside that mask, which refines the next guess.

![Mask2Former](images/mask2former.svg)

## Paper

| | |
|---|---|
| Title | [Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527) |
| Authors | Bowen Cheng et al. |
| Published | CVPR 2022 |

## The math

```math
X_l = \text{softmax} \big( \mathcal{M}_{l-1} + Q_l K_l^T \big) V_l + X_{l-1}
```

```math
\mathcal{M}_{l-1}(x, y) = 0 \;\; \text{if} \;\; M_{l-1}(x, y) = 1, \quad \text{else} \;\; -\infty
```

**Reading it:** $`M_{l-1}`$ is the mask predicted by the previous layer, cut at 0.5. Adding $`-\infty`$ before the softmax gives a weight of exactly zero.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: object queries; K and V: image features |
| 2. How is similarity scored? | Dot product plus a mask |
| 3. How are the scores normalised? | Softmax over the masked pixels |
| 4. Which tokens can interact? | Only pixels inside the predicted object |
| 5. What does it cost? | O(number of queries × N) per layer |

![Which tokens can interact](../patterns/i-mask.svg)

## Where is core attention here?

**Yes, it is there.** Core attention with a mask the model predicts for itself.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def masked_cross_attention(q, k, v, mask):
    """q: B x S x d. k, v: B x N x d. mask: B x S x N, True where looking is allowed."""
    empty = ~mask.any(-1, keepdim=True)          # fallback: look everywhere
    scores = (q @ k.transpose(1, 2)).masked_fill(~(mask | empty), float("-inf"))
    return scores.softmax(-1) @ v
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Trains faster than attending to the whole image.
- One design for three segmentation tasks.

**Weaknesses**
- A wrong early mask hides the right pixels.
- Empty masks need a fallback.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
