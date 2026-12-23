# Gated Linear Attention

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Like RetNet, but the forgetting is learned from the data: the model decides at each token what to forget.

![Gated Linear Attention](images/gated-linear-attention.svg)

## Paper

| | |
|---|---|
| Title | [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635) |
| Authors | Songlin Yang et al. |
| Published | ICML 2024 |

## The math

```math
S_t = \text{Diag}(\alpha_t) \, S_{t-1} + k_t v_t^T, \qquad o_t = S_t^T q_t
```

```math
\alpha_t = \sigma ( W_2 W_1 x_t )^{1/\tau}
```

**Reading it:** $`S_t`$ is a memory matrix and $`\alpha_t`$ a forget gate for each key channel. The gate uses a low-rank projection of rank 16, and $`\tau = 16`$ encourages slow forgetting.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the same tokens |
| 2. How is similarity scored? | Dot product, scaled by the forget gates between the two tokens |
| 3. How are the scores normalised? | None |
| 4. Which tokens can interact? | All past tokens, fading as the data dictates |
| 5. What does it cost? | O(n d²) for a full state; training is split into chunks |

![Which tokens can interact](../patterns/decay.svg)

## Where is core attention here?

**Partly: one step is changed.** Query, key and value roles remain. The state $`S_t`$ replaces the list of past keys and values, and the softmax is gone.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Forgetting adapts to content.
- Efficient training on GPUs through chunks.

**Weaknesses**
- Fixed-size memory.
- Old entries are faded, not selectively replaced.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
