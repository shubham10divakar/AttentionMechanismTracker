# Axial-DeepLab

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

Replace one expensive 2D attention with two cheap 1D ones: along the height, then along the width.

![Axial-DeepLab](images/axial-deeplab.svg)

## Paper

| | |
|---|---|
| Title | [Axial-DeepLab: Stand-Alone Axial-Attention for Panoptic Segmentation](https://arxiv.org/abs/2003.07853) |
| Authors | Huiyu Wang et al. |
| Published | ECCV 2020 |

## The math

```math
y_o = \sum_{p \in N(o)} \text{softmax}_p \big( q_o^T k_p + q_o^T r^q_{p-o} + k_p^T r^k_{p-o} \big) \, \big( v_p + r^v_{p-o} \big)
```

**Reading it:** N(o) is a line of m pixels through o. The r vectors encode the offset p - o for queries, keys and values.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: a pixel; K and V: pixels on its line |
| 2. How is similarity scored? | Dot product plus learned position terms |
| 3. How are the scores normalised? | Softmax along the line |
| 4. Which tokens can interact? | One column, then one row: together the whole image |
| 5. What does it cost? | O(N m) for line length m |

![Which tokens can interact](../patterns/i-axial.svg)

## Where is core attention here?

**Yes, it is there.** Core attention on lines, with position added to all three roles.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Global reach in two steps.
- Rich position encoding.

**Weaknesses**
- The two steps run in order, so a diagonal link passes through one middle pixel.
- More position weights than Swin.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
