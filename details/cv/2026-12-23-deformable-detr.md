# Deformable DETR

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

Rather than compare a query with every pixel, predict a few places to look and how much each one counts.

![Deformable DETR](images/deformable-detr.svg)

## Paper

| | |
|---|---|
| Title | [Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://arxiv.org/abs/2010.04159) |
| Authors | Xizhou Zhu et al. |
| Published | ICLR 2021 |

## The math

```math
\text{DeformAttn}(z_q, p_q, x) = \sum_{m=1}^{M} W_m \sum_{k=1}^{K} A_{mqk} \, W'_m \, x ( p_q + \Delta p_{mqk} )
```

```math
\sum_{k=1}^{K} A_{mqk} = 1
```

**Reading it:** $`p_q`$ is a reference point. The offsets $`\Delta p`$ and weights A are both linear functions of the query $`z_q`$. The weights pass through a softmax. The defaults are M = 8 heads and K = 4 points for each of 4 feature levels, read by bilinear sampling.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: object or pixel; no keys; V: sampled features |
| 2. How is similarity scored? | None: weights come straight from the query |
| 3. How are the scores normalised? | Softmax over the K points |
| 4. Which tokens can interact? | K learned points per head |
| 5. What does it cost? | O(K) per query, whatever the image size |

![Which tokens can interact](../patterns/i-points.svg)

## Where is core attention here?

**Partly: one step is changed.** Partly present. There is a query, a softmax and a weighted sum, but no keys, so nothing is compared. The sampling step comes from [Spatial Transformers](2026-12-23-spatial-transformer.md).

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Results from the paper

On COCO it reached 43.8 AP in 50 epochs, against 42.0 AP for DETR after 500. Small objects improved from 20.5 to 26.4 AP.

## Strengths and weaknesses

**Strengths**
- Trains far faster than the original DETR.
- Handles several scales easily.

**Weaknesses**
- It decides where to look before seeing what is there.
- Few points can miss objects.

*The equations and reported results on this page were checked against the paper on 2026-12-24.*
