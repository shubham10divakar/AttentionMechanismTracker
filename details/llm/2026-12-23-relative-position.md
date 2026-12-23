# Relative position (Shaw)

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Core attention does not know word order. This adds a learned vector for the distance between two tokens.

![Relative position (Shaw)](images/relative-position.svg)

## Paper

| | |
|---|---|
| Title | [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155) |
| Authors | Peter Shaw, Jakob Uszkoreit, Ashish Vaswani |
| Published | NAACL 2018 |

## The math

```math
e_{ij} = \frac{ q_i^T ( k_j + a^K_{ij} ) }{ \sqrt{d} }, \qquad a^K_{ij} = w^K_{\text{clip}(j - i, \; m)}
```

```math
z_i = \sum_j \text{softmax}_j ( e_{ij} ) \, ( v_j + a^V_{ij} )
```

**Reading it:** Distances are clipped to the range from -m to m, so only 2m + 1 vectors are learned.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: tokens; K and V: tokens plus a distance vector |
| 2. How is similarity scored? | Scaled dot product, including the distance |
| 3. How are the scores normalised? | Softmax |
| 4. Which tokens can interact? | All allowed tokens |
| 5. What does it cost? | O(n²), plus a small table of distance vectors |

![Which tokens can interact](../patterns/causal.svg)

## Where is core attention here?

**Yes, it is there.** Core attention is fully present, with position added to keys and values.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Order depends on distance, not absolute place.
- Few extra weights.

**Weaknesses**
- All distances beyond m look the same.
- Less convenient for fast kernels than RoPE.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
