# Attention Residuals

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Normally each layer's output is just added to a running sum. Here each layer chooses which earlier layers to read, using attention over depth instead of over tokens.

![Attention Residuals](images/attention-residuals.svg)

## Paper

| | |
|---|---|
| Title | [Attention Residuals](https://arxiv.org/abs/2603.15031) |
| Authors | Kimi Team |
| Published | Technical report, 2026 |

## The math

```math
h_l = \sum_{i=0}^{l-1} \alpha_{i \to l} \, v_i
```

```math
\alpha_{i \to l} = \frac{ \exp \big( w_l^T \, \text{RMSNorm}(v_i) \big) }{ \sum_{j=0}^{l-1} \exp \big( w_l^T \, \text{RMSNorm}(v_j) \big) }
```

**Reading it:** $`v_0`$ is the embedding, and $`v_i`$ is the output of layer i. $`w_l`$ is a learned query for layer l that starts at zero, so all layers begin with equal weight. A block version groups layers to save memory.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: a learned vector per layer; K and V: outputs of earlier layers |
| 2. How is similarity scored? | Dot product with normalised keys |
| 3. How are the scores normalised? | Softmax over earlier layers |
| 4. Which tokens can interact? | Same token, across all earlier layers |
| 5. What does it cost? | O(L²) per token for L layers; the block version is much cheaper |

![Which tokens can interact](../patterns/depth.svg)

## Where is core attention here?

**Yes, it is there.** Core attention turned sideways: it runs across layers, not tokens. The query is a learned vector instead of a projection of the token.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def attention_residual(layer_outputs, w):
    """layer_outputs: list of B x N x d tensors. w: learned d-vector for this layer."""
    v = torch.stack(layer_outputs)                              # L x B x N x d
    k = v / v.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()    # RMSNorm
    alpha = (k @ w).softmax(0)                                  # L x B x N
    return (alpha[..., None] * v).sum(0)
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- The paper reports a 1.25 times compute advantage and under 2% extra latency.
- Shows which earlier layers matter.

**Weaknesses**
- The full version stores every layer's output.
- New, with evidence mostly from its authors.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
