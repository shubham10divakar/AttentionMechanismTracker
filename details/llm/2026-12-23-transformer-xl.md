# Transformer-XL

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Long text is read in segments. The previous segment's hidden states are kept, so new tokens can still attend to them.

![Transformer-XL](images/transformer-xl.svg)

## Paper

| | |
|---|---|
| Title | [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860) |
| Authors | Zihang Dai et al. |
| Published | ACL 2019 |

## The math

```math
\tilde{h}_{\tau+1} = [ \text{stopgrad}(h_\tau) \, ; \, h_{\tau+1} ], \qquad q = h_{\tau+1} W_q, \quad k = \tilde{h}_{\tau+1} W_k, \quad v = \tilde{h}_{\tau+1} W_v
```

```math
A_{ij} = q_i^T k_j + q_i^T W_R R_{i-j} + u^T k_j + w^T W_R R_{i-j}
```

**Reading it:** $`R_{i-j}`$ is a fixed encoding of distance, and u and w are learned vectors. The four terms score content, content with distance, key importance, and distance alone.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: current segment; K and V: previous and current segments |
| 2. How is similarity scored? | Dot product plus three position terms |
| 3. How are the scores normalised? | Softmax |
| 4. Which tokens can interact? | Current past plus the cached segment |
| 5. What does it cost? | O(n (n + m)) for m cached tokens |

![Which tokens can interact](../patterns/memory.svg)

## Where is core attention here?

**Yes, it is there.** Core attention with a longer key and value list, and a richer score.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Reaches past the segment boundary.
- Avoids recomputing old states.

**Weaknesses**
- No gradient flows into the memory.
- Reach is limited by the memory size and depth.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
