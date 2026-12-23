# Focal

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

Like human sight: sharp detail near the centre and a blurry overview further out.

![Focal](images/focal-transformer.svg)

## Paper

| | |
|---|---|
| Title | [Focal Self-attention for Local-Global Interactions in Vision Transformers](https://arxiv.org/abs/2107.00641) |
| Authors | Jianwei Yang et al. |
| Published | NeurIPS 2021 |

## The math

```math
K = \big[ K^{(1)} ; \ldots ; K^{(L)} \big], \qquad V = \big[ V^{(1)} ; \ldots ; V^{(L)} \big]
```

```math
Y = \text{softmax} \left( \frac{Q K^T}{\sqrt{d}} + B \right) V
```

**Reading it:** Level l pools patches into blocks before making keys and values. Higher levels use larger blocks and cover a wider area. B is a relative position bias.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: window patches; K and V: tokens pooled at several scales |
| 2. How is similarity scored? | Scaled dot product plus a position bias |
| 3. How are the scores normalised? | Softmax over all levels together |
| 4. Which tokens can interact? | Near patches in detail, far patches as summaries |
| 5. What does it cost? | Proportional to the total number of tokens over all levels |

![Which tokens can interact](../patterns/i-focal.svg)

## Where is core attention here?

**Yes, it is there.** Core attention with a multi-scale key and value list.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Local detail and wide context in one layer.

**Weaknesses**
- Several pooling settings to choose.
- Slower in practice than its operation count suggests.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
