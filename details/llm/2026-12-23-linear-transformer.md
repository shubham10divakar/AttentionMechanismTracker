# Linear Transformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Replacing the softmax with a product of feature maps lets the multiplication be reordered, so the n × n matrix is never built.

![Linear Transformer](images/linear-transformer.svg)

## Paper

| | |
|---|---|
| Title | [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) |
| Authors | Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret |
| Published | ICML 2020 |

## The math

```math
y_i = \frac{ \sum_j \phi(q_i)^T \phi(k_j) \, v_j }{ \sum_j \phi(q_i)^T \phi(k_j) }, \qquad \phi(x) = \text{elu}(x) + 1
```

```math
y_i^T = \frac{ \phi(q_i)^T \Big( \sum_j \phi(k_j) v_j^T \Big) }{ \phi(q_i)^T \sum_j \phi(k_j) }
```

**Reading it:** The bracket in the second line is a d × d matrix that does not depend on i, so it is computed once. For generation it becomes a running state, like an RNN.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the same tokens |
| 2. How is similarity scored? | Dot product of positive feature maps |
| 3. How are the scores normalised? | Divide by the sum of scores |
| 4. Which tokens can interact? | All tokens, or all past tokens |
| 5. What does it cost? | O(n d²) instead of O(n² d) |

![Which tokens can interact](../patterns/causal.svg)

## Where is core attention here?

**Partly: one step is changed.** Same roles and weighted average, but the exponential score is gone. That is what removes the n × n matrix.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
def linear_attention(q, k, v):
    """q, k, v: B x N x d."""
    q, k = F.elu(q) + 1, F.elu(k) + 1
    state = k.transpose(1, 2) @ v                      # B x d x d, no N x N matrix
    norm = q @ k.sum(1, keepdim=True).transpose(1, 2)  # B x N x 1
    return (q @ state) / norm
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Linear in length.
- Constant memory per step when generating.

**Weaknesses**
- Weights are blurrier than softmax, so exact recall suffers.
- The d × d state can only hold so much.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
