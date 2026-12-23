# Sparse Transformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Full attention compares everything with everything. This splits the work over heads: one looks at a recent block, and another looks at every l-th token. Two steps together reach any earlier token.

![Sparse Transformer](images/sparse-transformer.svg)

## Paper

| | |
|---|---|
| Title | [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) |
| Authors | Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever |
| Published | arXiv, 2019 |

## The math

```math
\text{Attend}(X, S)_i = \text{softmax} \left( \frac{q_i K_{S_i}^T}{\sqrt{d}} \right) V_{S_i}
```

```math
S^{(1)}_i = \{ t, t+1, \ldots, i \}, \quad t = \max(0, i - l)
```

```math
S^{(2)}_i = \{ j \leq i : (i - j) \bmod l = 0 \}
```

**Reading it:** $`S_i`$ is the set of positions token i may read, and l is the stride, chosen close to $`\sqrt{n}`$.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of the same tokens |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax over the allowed set |
| 4. Which tokens can interact? | A local block plus every l-th earlier token |
| 5. What does it cost? | O(n √n) |

![Which tokens can interact](../patterns/strided.svg)

## Where is core attention here?

**Yes, it is there.** Core attention with a fixed sparse mask. Every kept pair is scored exactly as before.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Reaches any earlier token in two steps.
- Works for text, images and audio.

**Weaknesses**
- The pattern ignores content.
- Needs custom kernels to be fast.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
