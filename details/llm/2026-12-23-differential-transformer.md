# Differential Transformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Like noise-cancelling headphones: compute two attention maps and subtract one from the other, so weight on irrelevant tokens cancels.

![Differential Transformer](images/differential-transformer.svg)

## Paper

| | |
|---|---|
| Title | [Differential Transformer](https://arxiv.org/abs/2410.05258) |
| Authors | Tianzhu Ye et al. |
| Published | ICLR 2025 |

## The math

```math
\text{DiffAttn}(X) = \left( \text{softmax} \left( \frac{Q_1 K_1^T}{\sqrt{d}} \right) - \lambda \; \text{softmax} \left( \frac{Q_2 K_2^T}{\sqrt{d}} \right) \right) V
```

```math
\lambda = \exp ( \lambda_{q1} \cdot \lambda_{k1} ) - \exp ( \lambda_{q2} \cdot \lambda_{k2} ) + \lambda_{init}
```

```math
\lambda_{init} = 0.8 - 0.6 \, \exp \big( -0.3 (l - 1) \big)
```

**Reading it:** l is the layer number. Each head is normalised and then scaled by $`(1 - \lambda_{init})`$. The model uses half as many heads to keep the cost equal.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q and K: two sets per head; V: one set |
| 2. How is similarity scored? | Scaled dot product, twice |
| 3. How are the scores normalised? | Difference of two softmaxes |
| 4. Which tokens can interact? | All past tokens |
| 5. What does it cost? | O(n²), matched to a standard transformer by halving the heads |

![Which tokens can interact](../patterns/causal.svg)

## Where is core attention here?

**Partly: one step is changed.** Two copies of core attention share one value matrix, and one is subtracted from the other.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def differential_attention(q1, k1, q2, k2, v, lam):
    """All inputs B x N x d (v may be wider). No causal mask here."""
    scale = q1.shape[-1] ** 0.5
    a1 = (q1 @ k1.transpose(1, 2) / scale).softmax(-1)
    a2 = (q2 @ k2.transpose(1, 2) / scale).softmax(-1)
    return (a1 - lam * a2) @ v
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Sparser maps with less weight on noise.
- Weights can be negative, so a head can push information away.

**Weaknesses**
- The paper reports 5% to 12% lower throughput.
- Rows no longer sum to 1, so maps are harder to read as probabilities.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
