# Visual-Contrast Attention

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

It joins two ideas: agent-style middle tokens for speed, and differential attention to cancel noise.

![Visual-Contrast Attention](images/visual-contrast-attention.svg)

## Paper

| | |
|---|---|
| Title | [Linear Differential Vision Transformer: Learning Visual Contrasts via Pairwise Differentials](https://arxiv.org/abs/2511.00833) |
| Authors | Yifan Pu et al. |
| Published | arXiv, 2025; no venue seen in the text |

## The math

```math
\hat{v}_\pm = \text{softmax} \left( \frac{ t_\pm k^T }{ \sqrt{d} } \right) v, \qquad \hat{v} = (1 - \lambda_1^{init}) \, \text{RMSNorm} ( \hat{v}_+ - \lambda_1 \hat{v}_- )
```

```math
A = \text{softmax} \left( \frac{ q t_+^T }{ \sqrt{d} } \right) - \lambda_2 \, \text{softmax} \left( \frac{ q t_-^T }{ \sqrt{d} } \right)
```

```math
h = (1 - \lambda_2^{init}) \, \text{RMSNorm} ( A \hat{v} )
```

**Reading it:** $`t_+`$ and $`t_-`$ are pooled queries with two different learned position embeddings, for example 8 × 8 = 64 tokens each.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Middle tokens query patches, then patches query middle tokens |
| 2. How is similarity scored? | Scaled dot product, four times |
| 3. How are the scores normalised? | Differences of softmaxes |
| 4. Which tokens can interact? | All patches, through the middle tokens |
| 5. What does it cost? | O(N n d): linear in N |

![Which tokens can interact](../patterns/i-coarse.svg)

## Where is core attention here?

**Partly: one step is changed.** Core attention four times, subtracted in pairs. It is [Agent Attention](2026-12-23-agent-attention.md) plus the [Differential Transformer](../llm/2026-12-23-differential-transformer.md).

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Faster and more accurate than plain attention in the paper: DeiT-T rises from 72.2% to 75.6%.
- Drops into several backbones.

**Weaknesses**
- Combines two ideas, so ask which one brings the gain.
- Weights can be negative, so maps need careful reading.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
