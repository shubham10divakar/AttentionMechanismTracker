# DeepSeek Sparse Attention (V3.2)

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

A tiny, cheap scorer looks at all past tokens and picks the best 2,048. The expensive attention then runs only on those.

![DeepSeek Sparse Attention (V3.2)](images/deepseek-sparse-attention.svg)

## Paper

| | |
|---|---|
| Title | [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) |
| Authors | DeepSeek-AI |
| Published | Technical report, 2025 |

## The math

```math
I_{t,s} = \sum_{j=1}^{H_I} w^I_{t,j} \cdot \text{ReLU} \big( q^I_{t,j} \cdot k^I_s \big)
```

```math
S_t = \text{top-}k \, ( I_{t,:} )
```

```math
u_t = \text{Attn} \big( h_t, \; \{ c_s : s \in S_t \} \big)
```

**Reading it:** I is the indexer score, $`H_I`$ its small number of heads, and $`c_s`$ the cached latent from [MLA](2026-12-23-mla.md). The paper uses k = 2048. The indexer first learns to imitate full attention, then both train together.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: current token; K and V: the top-k cached latents |
| 2. How is similarity scored? | Light ReLU dot product to select, then scaled dot product |
| 3. How are the scores normalised? | Softmax over the selected tokens |
| 4. Which tokens can interact? | The 2,048 best past tokens |
| 5. What does it cost? | Main attention O(nk); the indexer is still O(n²) but much cheaper |

![Which tokens can interact](../patterns/topk.svg)

## Where is core attention here?

**Yes, it is there.** Core attention (as MLA) on a chosen subset, with a second, lighter query-key comparison doing the choosing.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Selection is per token, finer than blocks.
- Large savings at long context.

**Weaknesses**
- The indexer still touches every past token.
- Needs a two-stage training recipe.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
