# Routing Transformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

It groups queries and keys with online k-means. Each query attends only to keys in its own cluster.

![Routing Transformer](images/routing-transformer.svg)

## Paper

| | |
|---|---|
| Title | [Efficient Content-Based Sparse Attention with Routing Transformers](https://arxiv.org/abs/2003.05997) |
| Authors | Aurko Roy, Mohammad Saffar, Ashish Vaswani, David Grangier |
| Published | TACL 2021 |

## The math

```math
c(x) = \arg\max_{m} \; \mu_m^T x
```

```math
y_i = \sum_{j \,:\, c(k_j) = c(q_i)} \text{softmax}_j \left( \frac{q_i^T k_j}{\sqrt{d}} \right) v_j
```

**Reading it:** $`\mu_m`$ are cluster centres on the unit sphere, updated by a moving average. About $`\sqrt{n}`$ clusters balances the cost.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the same tokens |
| 2. How is similarity scored? | Scaled dot product inside a cluster |
| 3. How are the scores normalised? | Softmax inside the cluster |
| 4. Which tokens can interact? | Tokens in the same learned cluster |
| 5. What does it cost? | O(n^1.5 d) |

![Which tokens can interact](../patterns/cluster.svg)

## Where is core attention here?

**Yes, it is there.** Core attention inside learned clusters.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Sparsity adapts to content.
- Clusters are learned, unlike random hashes.

**Weaknesses**
- Clusters must be balanced to run efficiently.
- Adds a clustering step that can be unstable.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
