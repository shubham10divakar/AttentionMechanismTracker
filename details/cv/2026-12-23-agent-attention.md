# Agent Attention

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

A few agent tokens act as go-betweens: they first gather information from all patches, then hand it out.

![Agent Attention](images/agent-attention.svg)

## Paper

| | |
|---|---|
| Title | [Agent Attention: On the Integration of Softmax and Linear Attention](https://arxiv.org/abs/2312.08874) |
| Authors | Dongchen Han et al. |
| Published | ECCV 2024 |

## The math

```math
V_A = \text{softmax} \left( \frac{A K^T}{\sqrt{d}} \right) V \quad \text{(gather)}
```

```math
O = \text{softmax} \left( \frac{Q A^T}{\sqrt{d}} \right) V_A + \text{DWC}(V) \quad \text{(hand out)}
```

**Reading it:** A holds n agent tokens, usually made by pooling Q, with n much smaller than N. The paper also adds learned position biases to both scores.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Gather: agents query patches; hand out: patches query agents |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax, twice |
| 4. Which tokens can interact? | All patches, through n agents |
| 5. What does it cost? | O(N n d): linear in N |

![Which tokens can interact](../patterns/i-coarse.svg)

## Where is core attention here?

**Yes, it is there.** Core attention twice, through a small middle layer of tokens.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def agent_attention(q, k, v, agents):
    """q, k, v: B x N x d. agents: B x n x d."""
    gathered = F.scaled_dot_product_attention(agents, k, v)
    return F.scaled_dot_product_attention(q, agents, gathered)
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Keeps real softmax attention at linear cost.
- Simple to build.

**Weaknesses**
- Everything must pass through n agents.
- Fine one-to-one links are lost.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
