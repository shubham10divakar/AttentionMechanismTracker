# Nystromformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

It picks a few landmark tokens and rebuilds the full attention matrix from how everything relates to them.

![Nystromformer](images/nystromformer.svg)

## Paper

| | |
|---|---|
| Title | [Nyströmformer: A Nyström-Based Algorithm for Approximating Self-Attention](https://arxiv.org/abs/2102.03902) |
| Authors | Yunyang Xiong et al. |
| Published | AAAI 2021 |

## The math

```math
\hat{S} = \text{softmax} \left( \frac{Q \tilde{K}^T}{\sqrt{d}} \right) \, \text{softmax} \left( \frac{\tilde{Q} \tilde{K}^T}{\sqrt{d}} \right)^{+} \, \text{softmax} \left( \frac{\tilde{Q} K^T}{\sqrt{d}} \right)
```

```math
Y = \hat{S} V
```

**Reading it:** $`\tilde{Q}`$ and $`\tilde{K}`$ are m landmarks, made by averaging segments of tokens. The + marks a pseudo-inverse, computed by iteration.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: tokens, plus m averaged landmarks |
| 2. How is similarity scored? | Scaled dot product with landmarks |
| 3. How are the scores normalised? | Three softmaxes and a pseudo-inverse |
| 4. Which tokens can interact? | All tokens, through the landmarks |
| 5. What does it cost? | O(nm) for fixed m |

![Which tokens can interact](../patterns/lowrank.svg)

## Where is core attention here?

**Partly: one step is changed.** Core attention, rebuilt from smaller core attention matrices.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Approximates the softmax matrix itself.
- Few landmarks often suffice.

**Weaknesses**
- The pseudo-inverse can be unstable.
- Segment averages make it awkward for text generation.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
