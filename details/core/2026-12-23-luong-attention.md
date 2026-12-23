# Global vs local (Luong)

[Back to the full list](../../README.md#1-shared-basics) | Domain: shared basics | Written: 2026-12-23

## The idea

It compares simple scoring functions and asks whether to look at every source word (global) or only a window around a predicted position (local).

![Global vs local (Luong)](images/luong-attention.svg)

## Paper

| | |
|---|---|
| Title | [Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025) |
| Authors | Minh-Thang Luong, Hieu Pham, Christopher D. Manning |
| Published | EMNLP 2015 |

## The math

```math
\text{score}(h_t, \bar{h}_s) = h_t^T \bar{h}_s \;\; \text{(dot)}, \qquad h_t^T W_a \bar{h}_s \;\; \text{(general)}, \qquad v_a^T \tanh ( W_a [ h_t ; \bar{h}_s ] ) \;\; \text{(concat)}
```

```math
\text{global:} \quad a_t(s) = \text{softmax}_s \big( \text{score}(h_t, \bar{h}_s) \big)
```

```math
\text{local:} \quad p_t = S \cdot \sigma \big( v_p^T \tanh ( W_p h_t ) \big), \qquad a_t(s) \leftarrow a_t(s) \, \exp \left( - \frac{(s - p_t)^2}{2 \sigma_p^2} \right)
```

**Reading it:** $`h_t`$ is the decoder state, $`\bar{h}_s`$ the encoder state of word s, and S the source length. Local attention uses the window $`[p_t - D, p_t + D]`$ with $`\sigma_p = D/2`$.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: decoder state; K and V: encoder states |
| 2. How is similarity scored? | Dot product, bilinear or small network |
| 3. How are the scores normalised? | Softmax, with a Gaussian for the local version |
| 4. Which tokens can interact? | Global: all source words; local: a window of 2D + 1 |
| 5. What does it cost? | Global O(S) per output word; local O(D) |

![Which tokens can interact](../patterns/cross.svg)

## Where is core attention here?

**Partly: one step is changed.** The dot score is core attention without the $`\sqrt{d}`$ scaling. The general score corresponds to having learned query and key projections.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Dot scoring is fast and needs no extra weights.
- Local attention hints at later window methods.

**Weaknesses**
- Unscaled dot products can saturate the softmax in high dimensions.
- Predicting one window centre fails when the relevant words are scattered.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
