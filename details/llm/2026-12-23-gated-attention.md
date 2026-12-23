# Gated Attention

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Softmax forces a head to hand out a total weight of 1 even when nothing is relevant. A sigmoid gate on the output lets the head say "nothing here".

![Gated Attention](images/gated-attention.svg)

## Paper

| | |
|---|---|
| Title | [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708) |
| Authors | Zihan Qiu et al. |
| Published | NeurIPS 2025 (Best Paper) |

## The math

```math
Y = \text{softmax} \left( \frac{Q K^T}{\sqrt{d}} \right) V
```

```math
Y' = Y \odot \sigma ( X W_\theta )
```

**Reading it:** X is the layer input after normalisation. The gate has the same shape as Y, so every head and feature is gated separately.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: unchanged |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax, then a sigmoid gate on the output |
| 4. Which tokens can interact? | All past tokens |
| 5. What does it cost? | O(n²); the paper reports under 2% extra latency |

![Which tokens can interact](../patterns/causal.svg)

## Where is core attention here?

**Yes, it is there.** Core attention is fully present. One multiplication is added after it.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
class GatedAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out(y * torch.sigmoid(self.gate(x)))
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Tiny change with broad tests over 30+ variants.
- Weight on the first token fell from 46.7% to 4.8%.

**Weaknesses**
- The full version adds weights, though a one-gate-per-head version did nearly as well.
- Tested on language models, so vision needs its own check.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
