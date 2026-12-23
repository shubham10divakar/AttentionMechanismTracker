# Core attention: scaled dot-product and multi-head

[Back to the full list](../../README.md#1-shared-basics) | Family: shared basics | Written: 2026-12-23

**In one sentence:** each token asks a question (query), compares it with every token's label (key), and takes a weighted average of their contents (values).

**Why read this first:** almost every other page here changes one part of this recipe. [See where core attention appears](#where-core-attention-appears).

## Paper

| | |
|---|---|
| Title | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Authors | Ashish Vaswani et al. |
| Published | NIPS 2017 |

## The idea

![Anatomy of core attention](images/core-attention.svg)

Think of a library. Your **query** is what you want to know. Each book has a **key** on its spine and a **value** inside. You compare the query with every spine, then blend the contents of the best matches.

## Symbols

| Symbol | Meaning |
|---|---|
| $`X \in \mathbb{R}^{n \times d}`$ | n tokens with d features each |
| $`W^Q, W^K, W^V`$ | Learned projections |
| $`d_k`$ | Size of each query and key |
| $`A \in \mathbb{R}^{n \times n}`$ | Attention weights; each row sums to 1 |
| $`h`$ | Number of heads |

## The math

**Step 1. Make queries, keys and values:**

```math
Q = X W^Q, \qquad K = X W^K, \qquad V = X W^V
```

**Step 2. Score every pair:**

```math
S_{ij} = \frac{q_i^T k_j}{\sqrt{d_k}}
```

**Step 3. Normalise each row:**

```math
A_{ij} = \frac{ \exp ( S_{ij} ) }{ \sum_{m=1}^{n} \exp ( S_{im} ) }
```

**Step 4. Take the weighted average:**

```math
y_i = \sum_{j=1}^{n} A_{ij} \, v_j
```

**All together:**

```math
\text{Attention}(Q, K, V) = \text{softmax} \left( \frac{Q K^T}{\sqrt{d_k}} \right) V
```

**With several heads**, each head has its own projections and can look for something different:

```math
\text{head}_i = \text{Attention} ( X W^Q_i, \; X W^K_i, \; X W^V_i ), \qquad \text{MultiHead}(X) = [ \text{head}_1 ; \ldots ; \text{head}_h ] \, W^O
```

## Why divide by the square root of d?

If the entries of q and k are independent with mean 0 and variance 1, then

```math
\text{Var} ( q^T k ) = \sum_{l=1}^{d_k} \text{Var} ( q_l k_l ) = d_k
```

So scores grow like $`\sqrt{d_k}`$. Large scores push the softmax towards a single 1 and many 0s, and there its gradient almost vanishes:

```math
\frac{\partial A_{ij}}{\partial S_{im}} = A_{ij} ( \delta_{jm} - A_{im} )
```

If one weight is 1 and the rest are 0, every entry of this is 0. Dividing by $`\sqrt{d_k}`$ brings the variance back to 1.

## Worked example

Take $`d_k = 1`$, one query q = 1, keys (2, 1, 0) and values (10, 20, 30).

| Token | Score | $`e^{score}`$ | Weight | Weight × value |
|---|---|---|---|---|
| 1 | 2 | 7.39 | 0.665 | 6.65 |
| 2 | 1 | 2.72 | 0.245 | 4.89 |
| 3 | 0 | 1.00 | 0.090 | 2.70 |

The output is **14.25**. It leans towards token 1, but every token contributes.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Three learned projections of the tokens |
| 2. How is similarity scored? | Dot product divided by $`\sqrt{d_k}`$ |
| 3. How are the scores normalised? | Softmax, so each row sums to 1 |
| 4. Which tokens can interact? | All pairs, or only past tokens with a causal mask |
| 5. What does it cost? | O(n² d) time and an n × n weight map |

## Three common forms

| Form | Queries from | Keys and values from | Mask |
|---|---|---|---|
| Self-attention | The sequence | The same sequence | None |
| Causal self-attention | The sequence | The same sequence | Future tokens hidden |
| Cross-attention | One sequence | Another sequence | Usually none |

## Where core attention appears

Every mechanism in this repo falls into one of four groups.

| Group | What it means | Test |
|---|---|---|
| **Yes** | Query-key matching, a softmax-style average and values are all there. What changes is which tokens take part, or what is added around it. | You can recover core attention by removing the mask, sharing or add-on |
| **Changed** | The recipe is recognisable, but the score, the normalisation or one of the roles is replaced. | One of the four steps above has a different formula |
| **Gate** | Features are multiplied by learned weights. Nothing is matched, and values from different tokens are not averaged by similarity. | There is no query-key pair |
| **No** | No weights over tokens at all. | Steps 2 to 4 are missing |

| Group | Count | Mechanisms |
|---|---|---|
| **Yes** | 41 | [Scaled dot-product, multi-head](../core/2026-12-23-scaled-dot-product.md), [Multi-Query (MQA)](../llm/2026-12-23-mqa.md), [Grouped-Query (GQA)](../llm/2026-12-23-gqa.md), [Multi-Head Latent (MLA)](../llm/2026-12-23-mla.md), [Sparse Transformer](../llm/2026-12-23-sparse-transformer.md), [Longformer](../llm/2026-12-23-longformer.md), [BigBird](../llm/2026-12-23-bigbird.md), [Reformer](../llm/2026-12-23-reformer.md), [Routing Transformer](../llm/2026-12-23-routing-transformer.md), [Native Sparse Attention (NSA)](../llm/2026-12-23-nsa.md), [MoBA](../llm/2026-12-23-moba.md), [DeepSeek Sparse Attention (V3.2)](../llm/2026-12-23-deepseek-sparse-attention.md), [Compressed Sparse Attention (DeepSeek-V4)](../llm/2026-12-23-compressed-sparse-attention.md), [Linformer](../llm/2026-12-23-linformer.md), [Talking-Heads](../llm/2026-12-23-talking-heads.md), [Gated Attention](../llm/2026-12-23-gated-attention.md), [Relative position (Shaw)](../llm/2026-12-23-relative-position.md), [RoPE](../llm/2026-12-23-rope.md), [ALiBi](../llm/2026-12-23-alibi.md), [Transformer-XL](../llm/2026-12-23-transformer-xl.md), [Memorizing Transformers](../llm/2026-12-23-memorizing-transformers.md), [Infini-attention](../llm/2026-12-23-infini-attention.md), [Attention Residuals](../llm/2026-12-23-attention-residuals.md), [DANet](../cv/2026-12-23-danet.md), [CCNet](../cv/2026-12-23-ccnet.md), [ViT](../cv/2026-12-23-vit.md), [CaiT](../cv/2026-12-23-cait.md), [Swin](../cv/2026-12-23-swin.md), [Twins](../cv/2026-12-23-twins.md), [Focal](../cv/2026-12-23-focal-transformer.md), [CSWin](../cv/2026-12-23-cswin.md), [MaxViT](../cv/2026-12-23-maxvit.md), [Axial-DeepLab](../cv/2026-12-23-axial-deeplab.md), [PVT](../cv/2026-12-23-pvt.md), [DAT](../cv/2026-12-23-dat.md), [BiFormer](../cv/2026-12-23-biformer.md), [DaViT](../cv/2026-12-23-davit.md), [Agent Attention](../cv/2026-12-23-agent-attention.md), [Mask2Former](../cv/2026-12-23-mask2former.md), [TimeSformer](../cv/2026-12-23-timesformer.md), [Non-local](../cv/2026-12-23-non-local.md) |
| **Changed** | 24 | [Additive (Bahdanau)](../core/2026-12-23-additive-attention.md), [Soft vs hard (Show, Attend and Tell)](../core/2026-12-23-soft-hard-attention.md), [Global vs local (Luong)](../core/2026-12-23-luong-attention.md), [Linear Transformer](../llm/2026-12-23-linear-transformer.md), [Performer](../llm/2026-12-23-performer.md), [Nystromformer](../llm/2026-12-23-nystromformer.md), [RWKV](../llm/2026-12-23-rwkv.md), [RetNet](../llm/2026-12-23-retnet.md), [Gated Linear Attention](../llm/2026-12-23-gated-linear-attention.md), [DeltaNet](../llm/2026-12-23-deltanet.md), [Kimi Delta Attention (Kimi Linear)](../llm/2026-12-23-kimi-delta-attention.md), [Sparsemax](../llm/2026-12-23-sparsemax.md), [Entmax](../llm/2026-12-23-entmax.md), [Differential Transformer](../llm/2026-12-23-differential-transformer.md), [QUEST](../llm/2026-12-23-quest.md), [Poly-attention](../llm/2026-12-23-poly-attention.md), [GCNet](../cv/2026-12-23-gcnet.md), [Krause Attention](../cv/2026-12-23-krause-attention.md), [Deformable DETR](../cv/2026-12-23-deformable-detr.md), [XCiT](../cv/2026-12-23-xcit.md), [Focused Linear (FLatten)](../cv/2026-12-23-focused-linear-attention.md), [Visual-Contrast Attention](../cv/2026-12-23-visual-contrast-attention.md), [Entmax-1.5 ViT](../cv/2026-12-23-entmax-vit.md), [Slot Attention](../cv/2026-12-23-slot-attention.md) |
| **Gate** | 14 | [GSoP](../cv/2026-12-23-gsop.md), [SK-Net](../cv/2026-12-23-sk-net.md), [ECA-Net](../cv/2026-12-23-eca-net.md), [FcaNet](../cv/2026-12-23-fcanet.md), [Attention U-Net (medical)](../cv/2026-12-23-attention-unet.md), [BAM](../cv/2026-12-23-bam.md), [Triplet Attention](../cv/2026-12-23-triplet-attention.md), [Coordinate Attention](../cv/2026-12-23-coordinate-attention.md), [SimAM](../cv/2026-12-23-simam.md), [EMA](../cv/2026-12-23-ema.md), [VAN](../cv/2026-12-23-van.md), [SE-Net](../cv/2026-12-23-se-net.md), [CBAM](../cv/2026-12-23-cbam.md), [GAM (Global Attention Mechanism)](../cv/2026-12-23-gam.md) |
| **No** | 1 | [Spatial Transformer Network](../cv/2026-12-23-spatial-transformer.md) |

**Which part does each family change?**

| Part of the recipe | Mechanisms that change it |
|---|---|
| Where Q, K and V come from | [MQA](../llm/2026-12-23-mqa.md), [GQA](../llm/2026-12-23-gqa.md), [MLA](../llm/2026-12-23-mla.md), [CaiT](../cv/2026-12-23-cait.md), [GCNet](../cv/2026-12-23-gcnet.md), [Attention Residuals](../llm/2026-12-23-attention-residuals.md) |
| Score | [Additive](2026-12-23-additive-attention.md), [QUEST](../llm/2026-12-23-quest.md), [RoPE](../llm/2026-12-23-rope.md), [ALiBi](../llm/2026-12-23-alibi.md), [Krause](../cv/2026-12-23-krause-attention.md), [Poly-attention](../llm/2026-12-23-poly-attention.md) |
| Normalisation | [Sparsemax](../llm/2026-12-23-sparsemax.md), [Entmax](../llm/2026-12-23-entmax.md), [Differential](../llm/2026-12-23-differential-transformer.md), [Slot Attention](../cv/2026-12-23-slot-attention.md), [Linear Transformer](../llm/2026-12-23-linear-transformer.md) |
| Which tokens interact | [Longformer](../llm/2026-12-23-longformer.md), [NSA](../llm/2026-12-23-nsa.md), [Swin](../cv/2026-12-23-swin.md), [CSWin](../cv/2026-12-23-cswin.md), [CCNet](../cv/2026-12-23-ccnet.md), [BiFormer](../cv/2026-12-23-biformer.md) |
| Output | [Gated Attention](../llm/2026-12-23-gated-attention.md), [Talking-Heads](../llm/2026-12-23-talking-heads.md) |

[See the five answers for all 80 mechanisms side by side](../2026-12-23-five-questions.md).

## PyTorch code

```python
def core_attention(q, k, v, mask=None):
    """q, k, v: ... x N x d. mask: True where looking is allowed."""
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.out = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, x, context=None, mask=None):
        context = x if context is None else context          # cross-attention if given
        b, n, d = x.shape
        split = lambda t: t.view(b, -1, self.h, d // self.h).transpose(1, 2)
        y, weights = core_attention(split(self.q(x)), split(self.k(context)), split(self.v(context)), mask)
        return self.out(y.transpose(1, 2).reshape(b, n, d)), weights
```

The code assumes `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`.

## Strengths and weaknesses

**Strengths**
- Any two tokens can interact in one step.
- It runs in parallel over tokens.

**Weaknesses**
- Cost and memory grow with n².
- It has no sense of order: shuffling the tokens shuffles the output the same way. Position must be added.
- Weights must sum to 1, so a head cannot say "nothing here is relevant".
- Repeated without residual connections or MLPs, it pulls all tokens towards the same vector ([Dong et al., 2021](https://arxiv.org/abs/2103.03404)). This is worth remembering when looping an attention layer.

## Check your understanding

1. What happens to the weights if you multiply every query by 10?
2. Why can the softmax never give an exact zero?
3. In an n × n map, which way do you read what token i looks at: along a row or down a column?

*The math on this page is standard. It was written from general knowledge and checked by running the code.*
