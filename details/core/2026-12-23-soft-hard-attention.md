# Soft vs hard (Show, Attend and Tell)

[Back to the full list](../../README.md#1-shared-basics) | Domain: shared basics | Written: 2026-12-23

## The idea

While writing a caption, the model looks at image regions. Soft attention blends all regions. Hard attention picks one at random according to the weights.

![Soft vs hard (Show, Attend and Tell)](images/soft-hard-attention.svg)

## Paper

| | |
|---|---|
| Title | [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://arxiv.org/abs/1502.03044) |
| Authors | Kelvin Xu et al. |
| Published | ICML 2015 |

## The math

```math
e_{ti} = f_{att}(a_i, h_{t-1}), \qquad \alpha_{ti} = \frac{\exp(e_{ti})}{\sum_k \exp(e_{tk})}
```

```math
\text{soft:} \quad \hat{z}_t = \sum_i \alpha_{ti} \, a_i
```

```math
\text{hard:} \quad s_t \sim \text{Multinoulli}(\alpha_t), \qquad \hat{z}_t = \sum_i s_{ti} \, a_i
```

**Reading it:** $`a_i`$ is the feature of image region i, and $`h_{t-1}`$ is the caption state. Hard attention is not differentiable, so it is trained with a sampling-based gradient estimate (REINFORCE).

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: caption state; K and V: image regions |
| 2. How is similarity scored? | A small network on the pair |
| 3. How are the scores normalised? | Softmax over regions |
| 4. Which tokens can interact? | Soft: all regions; hard: one sampled region |
| 5. What does it cost? | Soft: O(L) per word for L regions; hard: one value read, but noisy training |

![Which tokens can interact](../patterns/i-all.svg)

## Where is core attention here?

**Partly: one step is changed.** Soft attention is core attention with an additive score. Hard attention keeps the same probabilities but replaces the weighted sum with a sample.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Weights can be drawn over the image.
- Hard attention reads only one region.

**Weaknesses**
- Hard attention has high-variance gradients.
- A soft map can spread thinly over many regions.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
