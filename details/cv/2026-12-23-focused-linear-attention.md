# Focused Linear (FLatten)

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

Linear attention spreads its weight too evenly. This sharpens the feature map and adds a small convolution to bring back detail.

![Focused Linear (FLatten)](images/focused-linear-attention.svg)

## Paper

| | |
|---|---|
| Title | [FLatten Transformer: Vision Transformer using Focused Linear Attention](https://arxiv.org/abs/2308.00442) |
| Authors | Dongchen Han, Xuran Pan, Yizeng Han, Shiji Song, Gao Huang |
| Published | ICCV 2023 |

## The math

```math
\phi_p(x) = f_p ( \text{ReLU}(x) ), \qquad f_p(x) = \frac{ \lVert x \rVert }{ \lVert x^{p} \rVert } \, x^{p}
```

```math
O = \phi_p(Q) \big( \phi_p(K)^T V \big) + \text{DWC}(V)
```

**Reading it:** $`x^p`$ is an element-wise power, with p = 3. It keeps a vector's length but pushes it towards its largest features. DWC is a depthwise convolution. The formula is shown as in the paper, which writes no normaliser.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of all patches |
| 2. How is similarity scored? | Dot product of focused feature maps |
| 3. How are the scores normalised? | Not written in the paper's formula; code usually divides by the sum |
| 4. Which tokens can interact? | All patches, plus a local convolution |
| 5. What does it cost? | O(N d²) |

![Which tokens can interact](../patterns/i-all.svg)

## Where is core attention here?

**Partly: one step is changed.** Same roles, with the softmax replaced by a kernel, as in [linear attention](../llm/2026-12-23-linear-transformer.md).

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def focus(x, p=3, eps=1e-6):
    x = F.relu(x) + eps
    powered = x ** p
    return powered * x.norm(dim=-1, keepdim=True) / powered.norm(dim=-1, keepdim=True)


def focused_linear(q, k, v, p=3):
    """q, k, v: B x N x d. Add a depthwise convolution of v for the full module."""
    q, k = focus(q, p), focus(k, p)
    norm = q @ k.sum(1, keepdim=True).transpose(1, 2)
    return (q @ (k.transpose(1, 2) @ v)) / norm
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Linear cost with sharper focus.
- DeiT-T gains 1.9 points in the paper.

**Weaknesses**
- Rank is limited by d, so it needs the convolution.
- Part of the gain may come from the convolution, not the attention.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
