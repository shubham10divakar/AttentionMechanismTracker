# Kimi Delta Attention (Kimi Linear)

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

It joins two ideas: DeltaNet's targeted overwriting and a forget gate for every channel. Three such layers are paired with one full attention layer.

![Kimi Delta Attention (Kimi Linear)](images/kimi-delta-attention.svg)

## Paper

| | |
|---|---|
| Title | [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) |
| Authors | Kimi Team |
| Published | Technical report, 2025 |

## The math

```math
S_t = ( I - \beta_t k_t k_t^T ) \, \text{Diag}(\alpha_t) \, S_{t-1} + \beta_t k_t v_t^T
```

```math
o_t = S_t^T q_t, \qquad y_t = W_o \big( \sigma ( W_g x_t ) \odot \text{RMSNorm}(o_t) \big)
```

**Reading it:** $`\alpha_t`$ forgets by channel and $`\beta_t`$ sets the writing strength. Gated DeltaNet uses one number in place of $`\text{Diag}(\alpha_t)`$. $`W_g`$ is low-rank in the paper.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the same tokens |
| 2. How is similarity scored? | Dot product through a gated memory |
| 3. How are the scores normalised? | No softmax; RMS norm and a sigmoid output gate |
| 4. Which tokens can interact? | All past tokens, faded or overwritten |
| 5. What does it cost? | O(n d²) for a full state; no cache growth in these layers |

![Which tokens can interact](../patterns/decay.svg)

## Where is core attention here?

**Partly: one step is changed.** Roles remain and the softmax is gone in these layers. True core attention (as MLA) returns in every fourth layer.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- The paper reports up to 75% less KV cache.
- The 3:1 mix had better validation loss than full attention in its ablation.

**Weaknesses**
- Needs the full attention layers for precise recall.
- Results come from the authors' own models.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
