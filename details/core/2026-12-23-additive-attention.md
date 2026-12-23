# Additive (Bahdanau)

[Back to the full list](../../README.md#1-shared-basics) | Domain: shared basics | Written: 2026-12-23

## The idea

Early translation models squeezed a whole sentence into one vector. This lets the decoder look back at every source word and choose which ones matter for the next output word.

![Additive (Bahdanau)](images/additive-attention.svg)

## Paper

| | |
|---|---|
| Title | [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) |
| Authors | Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio |
| Published | ICLR 2015 |

## The math

```math
e_{ij} = v^T \tanh ( W s_{i-1} + U h_j )
```

```math
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k} \exp(e_{ik})}
```

```math
c_i = \sum_{j} \alpha_{ij} \, h_j
```

**Reading it:** $`s_{i-1}`$ is the previous decoder state, $`h_j`$ is the encoder state of source word j, and $`c_i`$ is the context passed to the decoder. $`W`$, $`U`$ and $`v`$ are learned.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Q: decoder state; K and V: encoder states |
| 2. How is similarity scored? | A one-layer tanh network on the pair |
| 3. How are the scores normalised? | Softmax over source words |
| 4. Which tokens can interact? | Each output word sees every source word |
| 5. What does it cost? | O(T_x T_y) network evaluations for source and target lengths |

![Which tokens can interact](../patterns/cross.svg)

## Where is core attention here?

**Partly: one step is changed.** This is the ancestor. The three steps of score, softmax and weighted sum are already here. Core attention later swapped the small network for a scaled dot product, and gave keys and values separate projections.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Removes the fixed-length bottleneck.
- Learns word alignment without labels.
- Works when query and key sizes differ.

**Weaknesses**
- Slower than a dot product, because each pair passes through a network.
- Tied to a recurrent decoder, so it cannot run in parallel over output words.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
