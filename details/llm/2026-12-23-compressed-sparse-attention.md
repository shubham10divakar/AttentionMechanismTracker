# Compressed Sparse Attention (DeepSeek-V4)

[Back to the full list](../../README.md#2-llm-domain) | Domain: language models | Written: 2026-12-23

## The idea

It shrinks the history first, merging every 4 tokens into one entry, and only then selects the best entries. A sister version (HCA) merges 128 tokens and skips selection.

![Compressed Sparse Attention (DeepSeek-V4)](images/compressed-sparse-attention.svg)

## Paper

| | |
|---|---|
| Title | [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) |
| Authors | DeepSeek-AI |
| Published | Technical report, 2026 |

## The math

```math
C^{comp}_i = \sum_{j \in \text{window}(i)} \text{softmax}_j ( Z_j ) \odot C_j
```

```math
S_t = \text{top-}k \, \big( \text{indexer} ( q_t, C^{comp} ) \big)
```

```math
o_t = \text{Attn} \big( q_t, \; C^{comp}_{S_t} \cup \text{recent tokens} \big)
```

**Reading it:** C are candidate entries and Z their learned compression weights. This is a simplified form: the paper builds each entry from two overlapping series. CSA uses a ratio of 4 with k = 512 or 1024. A window of 128 recent tokens stays uncompressed.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: current token; K and V: one shared compressed entry |
| 2. How is similarity scored? | Light indexer to select, then dot product |
| 3. How are the scores normalised? | Softmax over selected entries |
| 4. Which tokens can interact? | Top-k summaries plus 128 recent tokens |
| 5. What does it cost? | About k + 128 entries per query, from a history shortened 4 times |

![Which tokens can interact](../patterns/compressed.svg)

## Where is core attention here?

**Yes, it is there.** Core attention over compressed summaries. A softmax-weighted sum also does the compressing.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Cuts both memory and compute at very long context.
- Recent tokens keep full detail.

**Weaknesses**
- Merging loses exact older tokens.
- Complex, with several interacting parts.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
