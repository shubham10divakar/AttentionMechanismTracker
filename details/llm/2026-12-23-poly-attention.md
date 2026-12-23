# Poly-attention

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Core attention scores pairs. This scores groups of three or more tokens at once, using a polynomial to say which interactions count.

![Poly-attention](images/poly-attention.svg)

## Paper

| | |
|---|---|
| Title | [Poly-attention: a general scheme for higher-order self-attention](https://arxiv.org/abs/2602.02422) |
| Authors | Sayak Chakrabarti, Toniann Pitassi, Josh Alman |
| Published | arXiv, 2026; no venue stated |

## The math

```math
Y_{\ell_1} = \frac{ \sum_{\ell_2, \ldots, \ell_t} \exp \big( \tfrac{1}{d} \, h ( Q^{(1)}_{\ell_1}, \ldots, Q^{(t)}_{\ell_t} ) \big) \; V^{(2)}_{\ell_2} \odot \cdots \odot V^{(t)}_{\ell_t} }{ \sum_{\ell_2, \ldots, \ell_t} \exp \big( \tfrac{1}{d} \, h ( Q^{(1)}_{\ell_1}, \ldots, Q^{(t)}_{\ell_t} ) \big) }
```

```math
h = x_1 x_2 \;\; \text{(self-attention)}, \qquad h = x_1 x_2 + x_2 x_3 \;\; \text{(tree)}, \qquad h = x_1 x_2 + x_2 x_3 + x_3 x_1 \;\; \text{(Strassen)}
```

**Reading it:** Each product in h becomes an inner product of the matching rows. t is the number of tokens in a group.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q(1) gives queries; Q(2) to Q(t) act as keys, each with its own values |
| 2. How is similarity scored? | A polynomial of inner products over a group |
| 3. How are the scores normalised? | Softmax over all groups |
| 4. Which tokens can interact? | Every group of t tokens |
| 5. What does it cost? | Tree form O(n²); Strassen form about O(n^2.37) in theory; general forms cost more |

![Which tokens can interact](../patterns/full.svg)

## Where is core attention here?

**Partly: one step is changed.** Core attention is the simplest case, with $`h = x_1 x_2`$.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Tree versions can chain lookups in one layer at quadratic cost.
- Clear theory of cost against power.

**Weaknesses**
- Mainly theoretical so far.
- Non-tree forms are expensive.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
