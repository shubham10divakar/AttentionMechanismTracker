# Memorizing Transformers

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Store old keys and values in a large external memory. For each query, fetch the closest few and attend to them.

![Memorizing Transformers](images/memorizing-transformers.svg)

## Paper

| | |
|---|---|
| Title | [Memorizing Transformers](https://arxiv.org/abs/2203.08913) |
| Authors | Yuhuai Wu, Markus N. Rabe, DeLesley Hutchins, Christian Szegedy |
| Published | ICLR 2022 |

## The math

```math
V_m = \text{Attn} \big( q, \; \text{top-}k \text{ nearest memories} \big), \qquad V_c = \text{Attn} ( q, K_{local}, V_{local} )
```

```math
V_a = g \odot V_m + (1 - g) \odot V_c, \qquad g = \sigma ( b_g )
```

**Reading it:** $`b_g`$ is one learned number per head. Memories are found by approximate nearest-neighbour search and receive no gradient.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: current token; K and V: local tokens and retrieved memories |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax for each source, then a learned gate |
| 4. Which tokens can interact? | Local context plus the k nearest memories |
| 5. What does it cost? | Local cost plus a nearest-neighbour search per query |

![Which tokens can interact](../patterns/memory.svg)

## Where is core attention here?

**Yes, it is there.** Core attention runs twice, once on local tokens and once on retrieved ones.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Very long reach at low cost.
- Can use new facts without retraining.

**Weaknesses**
- Old keys drift as the model trains.
- Search adds system complexity.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
