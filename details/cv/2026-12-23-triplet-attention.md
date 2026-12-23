# Triplet Attention

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

CBAM's spatial step looks at the height-width plane. Triplet also looks at the channel-height and channel-width planes by rotating the tensor.

![Triplet Attention](images/triplet-attention.svg)

## Paper

| | |
|---|---|
| Title | [Rotate to Attend: Convolutional Triplet Attention Module](https://arxiv.org/abs/2010.03045) |
| Authors | Diganta Misra, Trikay Nalamada, Ajay Uppili Arasanipalai, Qibin Hou |
| Published | WACV 2021 |

## The math

```math
\text{Zpool}(x) = [ \max\nolimits_{0} (x) \, ; \, \text{avg}_{0} (x) ]
```

```math
\omega(x) = \sigma \big( f^{7 \times 7} ( \text{Zpool}(x) ) \big)
```

```math
y = \frac{1}{3} \big( x \, \omega(x) + R_1^{-1} [ R_1 x \; \omega(R_1 x) ] + R_2^{-1} [ R_2 x \; \omega(R_2 x) ] \big)
```

**Reading it:** $`R_1`$ and $`R_2`$ rotate the tensor so that height or width takes the place of the channel axis. Zpool pools over the first axis. Each branch has its own convolution.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | No queries or keys: the input scores itself |
| 2. How is similarity scored? | A 7 × 7 convolution in three planes |
| 3. How are the scores normalised? | Sigmoid |
| 4. Which tokens can interact? | A local window in each of three planes |
| 5. What does it cost? | About 3 × 98 = 294 weights, whatever the channel count |

![Which tokens can interact](../patterns/local.svg)

## Where is core attention here?

**No, only a gate.** Gate only. There is no query-key match.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
class TripletAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(2, 1, 7, padding=3, bias=False) for _ in range(3))

    def branch(self, conv, x):
        pooled = torch.cat([x.amax(1, keepdim=True), x.mean(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(conv(pooled))

    def forward(self, x):                                  # B x C x H x W
        a = self.branch(self.convs[0], x)
        b = self.branch(self.convs[1], x.transpose(1, 2)).transpose(1, 2)
        c = self.branch(self.convs[2], x.transpose(1, 3)).transpose(1, 3)
        return (a + b + c) / 3
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Links channel and position with almost no parameters.
- No channel bottleneck.

**Weaknesses**
- Treats channel order as if it had meaning.
- Rotations cost memory traffic.

*The equations on this page were written from general knowledge and have not yet been checked line by line against the paper. Confirm them before citing. The publication venue may come from general knowledge.*
