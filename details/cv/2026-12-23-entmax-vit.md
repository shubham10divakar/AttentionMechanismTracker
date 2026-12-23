# Entmax-1.5 ViT

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

In long training, global meaning leaks into patch features that should stay local. Letting weights reach exactly zero limits this leak.

![Entmax-1.5 ViT](images/entmax-vit.svg)

## Paper

| | |
|---|---|
| Title | [Vision Transformers Need Better Token Interaction](https://arxiv.org/abs/2605.23868) |
| Authors | Linxiang Su |
| Published | arXiv preprint, 2026 |

## The math

```math
A = \text{entmax}_{1.5} \left( \frac{Q K^T}{\sqrt{d}} \right), \qquad \text{entmax}_{1.5}(z)_i = \big[ z_i / 2 - \tau \big]_{+}^{2}
```

```math
Y = A V
```

**Reading it:** $`\tau`$ makes each row sum to 1. The full explanation is on the [entmax page](../llm/2026-12-23-entmax.md).

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: projections of all patches |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Entmax-1.5: weak links get exactly zero |
| 4. Which tokens can interact? | All patches are reachable, but few are used |
| 5. What does it cost? | O(N²), plus finding the threshold |

![Which tokens can interact](../patterns/i-all.svg)

## Where is core attention here?

**Partly: one step is changed.** Core attention with only the softmax replaced.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Segmentation improved clearly: +5.98 mIoU on VOC in the paper.
- One-line change in principle.

**Weaknesses**
- ImageNet linear probing barely moved, from 69.50% to 70.06%.
- Tested on one backbone size and one training schedule.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
