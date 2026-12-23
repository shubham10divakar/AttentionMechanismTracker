# Performer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

It also avoids the n × n matrix, but aims to approximate the real softmax by using random features.

![Performer](images/performer.svg)

## Paper

| | |
|---|---|
| Title | [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794) |
| Authors | Krzysztof Choromanski et al. |
| Published | ICLR 2021 |

## The math

```math
\exp ( q^T k ) = \mathbb{E}_{\omega \sim N(0, I)} \Big[ \exp \big( \omega^T q - \tfrac{1}{2} \lVert q \rVert^2 \big) \, \exp \big( \omega^T k - \tfrac{1}{2} \lVert k \rVert^2 \big) \Big]
```

```math
\phi(x) = \frac{1}{\sqrt{m}} \, e^{- \lVert x \rVert^2 / 2} \, \big( e^{\omega_1^T x}, \ldots, e^{\omega_m^T x} \big)
```

```math
Y \approx D^{-1} \, \phi(Q) \big( \phi(K)^T V \big)
```

**Reading it:** m is the number of random features and D holds the row sums. All features are positive, which keeps the estimate stable. Orthogonal random vectors lower the error.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the same tokens |
| 2. How is similarity scored? | Dot product of random positive features |
| 3. How are the scores normalised? | Divide by the sum of scores |
| 4. Which tokens can interact? | All tokens, or all past tokens |
| 5. What does it cost? | O(n m d) |

![Which tokens can interact](../patterns/causal.svg)

## Where is core attention here?

**Partly: one step is changed.** An approximation of core attention. With endless random features it would equal the softmax version.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Backed by theory, with an unbiased kernel estimate.
- Linear in length.

**Weaknesses**
- Error grows when scores are large, so sharp attention is hard to copy.
- Random features add noise.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
