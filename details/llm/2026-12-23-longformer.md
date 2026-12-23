# Longformer

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Most tokens only need their neighbours. A few special tokens, such as the classification token or a question, need the whole document. Longformer gives each what it needs.

![Longformer](images/longformer.svg)

## Paper

| | |
|---|---|
| Title | [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) |
| Authors | Iz Beltagy, Matthew E. Peters, Arman Cohan |
| Published | arXiv, 2020 |

## The math

```math
S_i = \{ j : \lvert i - j \rvert \leq w/2 \} \cup G \quad (i \notin G), \qquad S_i = \{ 1, \ldots, n \} \quad (i \in G)
```

```math
y_i = \text{softmax} \left( \frac{q_i K_{S_i}^T}{\sqrt{d}} \right) V_{S_i}
```

**Reading it:** w is the window size and G is the set of global tokens. Global tokens have their own query, key and value projections.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: same tokens, with separate projections for global tokens |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax over the allowed set |
| 4. Which tokens can interact? | A window, plus global tokens that see and are seen by all |
| 5. What does it cost? | O(n (w + g)) for g global tokens |

![Which tokens can interact](../patterns/longformer.svg)

## Where is core attention here?

**Yes, it is there.** Core attention with a window-plus-global mask. This is one of the common meanings of "global attention".

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Cost grows linearly with length.
- Lets you mark task-specific tokens as global.

**Weaknesses**
- You must decide which tokens are global.
- Distant ordinary tokens connect only through layers or global tokens.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
