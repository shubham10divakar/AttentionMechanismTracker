# Infini-attention

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

Use normal attention inside the current segment, and compress everything older into one fixed-size memory matrix.

![Infini-attention](images/infini-attention.svg)

## Paper

| | |
|---|---|
| Title | [Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention](https://arxiv.org/abs/2404.07143) |
| Authors | Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal |
| Published | arXiv, 2024 |

## The math

```math
A_{mem} = \frac{ \sigma(Q) \, M_{s-1} }{ \sigma(Q) \, z_{s-1} }, \qquad \sigma(x) = \text{elu}(x) + 1
```

```math
M_s = M_{s-1} + \sigma(K)^T V, \qquad z_s = z_{s-1} + \sum_t \sigma(K_t)
```

```math
A = \text{sigmoid}(\beta) \odot A_{mem} + \big( 1 - \text{sigmoid}(\beta) \big) \odot A_{dot}
```

**Reading it:** M is the memory, z its normaliser, and $`\beta`$ a learned number per head. $`A_{dot}`$ is ordinary attention within the segment.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: current token; K and V: the segment, plus a memory matrix |
| 2. How is similarity scored? | Dot product locally, feature-map product for memory |
| 3. How are the scores normalised? | Softmax locally, division by z for memory |
| 4. Which tokens can interact? | The segment exactly, and all older text approximately |
| 5. What does it cost? | O(segment²), plus a fixed-size memory |

![Which tokens can interact](../patterns/memory.svg)

## Where is core attention here?

**Yes, it is there.** Core attention handles the segment. [Linear attention](2026-12-23-linear-transformer.md) handles the past.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Memory size does not grow with length.
- Simple to add to existing models.

**Weaknesses**
- A fixed memory must blur old details.
- Older text can only be recalled approximately.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
