# TimeSformer

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

Full attention over a video is too large. This splits it: first compare the same place across time, then all places within a frame.

![TimeSformer](images/timesformer.svg)

## Paper

| | |
|---|---|
| Title | [Is Space-Time Attention All You Need for Video Understanding?](https://arxiv.org/abs/2102.05095) |
| Authors | Gedas Bertasius, Heng Wang, Lorenzo Torresani |
| Published | ICML 2021 |

## The math

```math
\text{time:} \quad \alpha^{time}_{(p,t)} = \text{softmax}_{t'} \left( \frac{ q_{(p,t)}^T k_{(p,t')} }{ \sqrt{D_h} } \right)
```

```math
\text{space:} \quad \alpha^{space}_{(p,t)} = \text{softmax}_{p'} \left( \frac{ q_{(p,t)}^T k_{(p',t)} }{ \sqrt{D_h} } \right)
```

**Reading it:** p is the patch position and t the frame. The class token is left out here for clarity. Each step has its own projections and residual connection.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q, K, V: patches, with new projections in each step |
| 2. How is similarity scored? | Scaled dot product |
| 3. How are the scores normalised? | Softmax over time, then over space |
| 4. Which tokens can interact? | Same place in all frames, then all places in one frame |
| 5. What does it cost? | N + F + 2 comparisons per patch instead of NF + 1 |

![Which tokens can interact](../patterns/i-time.svg)

## Where is core attention here?

**Yes, it is there.** Core attention twice: along time, then across space.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Practical for long clips.
- Clear split between motion and appearance.

**Weaknesses**
- A moving object changes place, so the time step can miss it.
- Needs large-scale pretraining.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
