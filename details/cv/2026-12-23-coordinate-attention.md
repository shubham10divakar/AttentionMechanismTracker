# Coordinate Attention

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

SE's global pooling throws away position. Pooling along rows and columns separately keeps track of where things are.

![Coordinate Attention](images/coordinate-attention.svg)

## Paper

| | |
|---|---|
| Title | [Coordinate Attention for Efficient Mobile Network Design](https://arxiv.org/abs/2103.02907) |
| Authors | Qibin Hou, Daquan Zhou, Jiashi Feng |
| Published | CVPR 2021 |

## The math

```math
z^h_c(h) = \frac{1}{W} \sum_{j} x_c(h, j), \qquad z^w_c(w) = \frac{1}{H} \sum_{i} x_c(i, w)
```

```math
f = \delta \big( F_1 ( [ z^h ; z^w ] ) \big) \;\; \to \;\; f^h, f^w
```

```math
g^h = \sigma ( F_h ( f^h ) ), \qquad g^w = \sigma ( F_w ( f^w ) )
```

```math
y_c(i, j) = x_c(i, j) \, g^h_c(i) \, g^w_c(j)
```

**Reading it:** $`F_1`$ is a shared 1 × 1 convolution to C / r channels, with r = 32. $`F_h`$ and $`F_w`$ restore C channels.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | No queries or keys: the input scores itself |
| 2. How is similarity scored? | 1 × 1 convolutions on row and column averages |
| 3. How are the scores normalised? | Sigmoid |
| 4. Which tokens can interact? | Each position is shaped by its whole row and column |
| 5. What does it cost? | Small: MobileNetV2 grows from 3.5M to 3.95M parameters |

![Which tokens can interact](../patterns/rowcol.svg)

## Where is core attention here?

**No, only a gate.** Gate only. There is no query-key match.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
class CoordinateAttention(nn.Module):
    def __init__(self, channels, r=32):
        super().__init__()
        hidden = max(8, channels // r)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.BatchNorm2d(hidden), nn.Hardswish())
        self.fh = nn.Conv2d(hidden, channels, 1)
        self.fw = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        h, w = x.shape[2:]
        rows = x.mean(3, keepdim=True)                            # B x C x H x 1
        cols = x.mean(2, keepdim=True).transpose(2, 3)            # B x C x W x 1
        f = self.shared(torch.cat([rows, cols], dim=2))
        fh, fw = f.split([h, w], dim=2)
        return x * torch.sigmoid(self.fh(fh)) * torch.sigmoid(self.fw(fw)).transpose(2, 3)
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only.

## Strengths and weaknesses

**Strengths**
- Encodes position and channel together.
- In the paper, MobileNetV2 gains 2.0 points against 1.3 for CBAM.

**Weaknesses**
- The weight is a row term times a column term, so it cannot outline a diagonal or scattered shape.
- Results focus on small mobile networks.

*The equations and any reported results on this page were checked against the paper on 2026-12-23. The publication venue may come from general knowledge.*
