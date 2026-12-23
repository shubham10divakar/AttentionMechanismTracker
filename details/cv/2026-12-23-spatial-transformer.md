# STN: Spatial Transformer Networks

[Back to the full list](../../README.md#3-cv-domain) | Family: spatial attention | Written: 2026-12-23

**In one sentence:** a Spatial Transformer predicts how to crop, rotate or scale its input, then resamples it, so later layers see the important region in a standard pose.

**Not to be confused with** the *spatial attention map* in [CBAM](2026-12-23-cbam.md#part-2-spatial-attention). CBAM multiplies each position by a weight. STN *moves* pixels and has no weight map.

## Paper

| | |
|---|---|
| Title | [Spatial Transformer Networks](https://arxiv.org/abs/1506.02025) |
| Authors | Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu |
| Published | NIPS 2015 (arXiv, June 2015) |
| Tutorial | [PyTorch: Spatial Transformer Networks](https://pytorch.org/tutorials/intermediate/spatial_transformer_tutorial.html) |

## The idea

![Spatial Transformer pipeline](images/stn-pipeline.svg)

CNNs handle small shifts well but struggle with large changes in position, scale or rotation. Instead of learning every variation, STN learns to undo it.

## Symbols

| Symbol | Meaning |
|---|---|
| $`U \in \mathbb{R}^{C \times H \times W}`$ | Input feature map or image |
| $`V \in \mathbb{R}^{C \times H' \times W'}`$ | Output, whose size you choose |
| $`\theta`$ | Transform parameters (6 numbers for an affine transform) |
| $`(x^t_i, y^t_i)`$ | Position of output pixel i (the *target*) |
| $`(x^s_i, y^s_i)`$ | Where that pixel reads from in the input (the *source*) |

Coordinates for the transform are normalised so that -1 and 1 are the image edges.

## The math

**Step 1. Localisation network.** Any small network that ends in the transform parameters:

```math
\theta = f_{loc}(U)
```

**Step 2. Grid generator.** For each output pixel, compute where to read from:

```math
\begin{pmatrix} x^s_i \\ y^s_i \end{pmatrix}
=
\begin{bmatrix} \theta_{11} & \theta_{12} & \theta_{13} \\ \theta_{21} & \theta_{22} & \theta_{23} \end{bmatrix}
\begin{pmatrix} x^t_i \\ y^t_i \\ 1 \end{pmatrix}
```

![Sampling grid](images/stn-grid.svg)

The direction matters: the transform maps **output to input**. Looking backwards guarantees that every output pixel gets a value, with no holes.

**The attention special case** allows only cropping, shifting and uniform scaling:

```math
A_\theta = \begin{bmatrix} s & 0 & t_x \\ 0 & s & t_y \end{bmatrix}
```

With $`s < 1`$ the grid covers a smaller part of the input, so the output is *zoomed in* on the point $`(t_x, t_y)`$.

**Step 3. Bilinear sampler.** Source points rarely land exactly on a pixel, so blend the four nearest. Here the source coordinates are in pixel units:

```math
V^c_i = \sum_{n=1}^{H} \sum_{m=1}^{W} U^c_{nm} \, \max(0, 1 - \lvert x^s_i - m \rvert) \, \max(0, 1 - \lvert y^s_i - n \rvert)
```

Both $`\max`$ terms are zero for any pixel more than one step away, so only the four neighbours count.

## Why it can be trained

The sampler has a usable gradient with respect to *where* it reads:

```math
\frac{\partial V^c_i}{\partial x^s_i} = \sum_{n} \sum_{m} U^c_{nm} \, \max(0, 1 - \lvert y^s_i - n \rvert) \, g(m)
```

```math
g(m) = \begin{cases} 0 & \text{if } \lvert m - x^s_i \rvert \geq 1 \\ 1 & \text{if } m \geq x^s_i \\ -1 & \text{if } m < x^s_i \end{cases}
```

In words: the gradient is the right neighbour minus the left neighbour. If moving right increases the value, the network knows it. The chain rule then carries this back through the grid to $`\theta`$, so no box labels are needed.

## Worked example

Four neighbouring pixels, reading at x = 0.25 and y = 0.5 between them:

| | x = 0 | x = 1 |
|---|---|---|
| y = 0 | 10 | 20 |
| y = 1 | 30 | 40 |

- Blend along the top: 0.75 × 10 + 0.25 × 20 = 12.5
- Blend along the bottom: 0.75 × 30 + 0.25 × 40 = 32.5
- Blend vertically: 0.5 × 12.5 + 0.5 × 32.5 = **22.5**

The gradient with respect to x is 0.5 × (20 - 10) + 0.5 × (40 - 30) = **10**, so moving right raises the value.

## Cost

The grid and sampler have **no learnable parameters**. All the weights are in the localisation network, whose size you choose. Sampling costs about four reads per output value.

## PyTorch code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialTransformer(nn.Module):
    def __init__(self, channels, out_size=None):
        super().__init__()
        self.out_size = out_size
        self.loc = nn.Sequential(
            nn.Conv2d(channels, 16, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 6),
        )
        # Start as "change nothing"
        nn.init.zeros_(self.loc[-1].weight)
        self.loc[-1].bias.data = torch.tensor([1.0, 0, 0, 0, 1.0, 0])

    def forward(self, x):
        b, c, h, w = x.shape
        out_h, out_w = self.out_size or (h, w)
        theta = self.loc(x).view(b, 2, 3)
        grid = F.affine_grid(theta, (b, c, out_h, out_w), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False)
```

**Practical tip:** start from the identity transform, as above. A random start can point the grid outside the image, where there is little gradient to recover from. A lower learning rate for the localisation network often helps too.

## Results from the paper

| Task | Baseline | With STN |
|---|---|---|
| Translated, cluttered MNIST (error) | 3.5% (CNN) | **1.7%** |
| Street View House Numbers, 64 px (sequence error) | 3.9% (previous best) | **3.6%** |
| CUB-200-2011 birds (accuracy) | 82.3% (their CNN, 224 px) | **84.1%** (four transformers, 448 px) |

The birds comparison also changes the input resolution, so not all of that gain can be credited to the transformer.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | None: a small network predicts a transform |
| 2. How is similarity scored? | None: positions are computed, not compared |
| 3. How are the scores normalised? | None: bilinear weights already sum to 1 |
| 4. Which tokens can interact? | Each output reads four input pixels |
| 5. What does it cost? | The localisation network, plus about four reads per output value |

## Where is core attention here?

**No.** Absent. It moves sampling points instead of scoring tokens. Its sampler does return in Deformable DETR and DAT.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## Strengths and weaknesses

**Strengths**
- Learns to localise from class labels alone.
- Discarding background can make later layers cheaper.
- The learned crop is easy to inspect.

**Weaknesses**
- One transform gives one region. Several scattered objects or lesions need several transformers.
- It can collapse to a poor crop early and stay there.
- Strong downsampling with bilinear reads causes aliasing, because only four pixels are used.
- An affine transform cannot follow free-form shapes.

## Check your understanding

1. Why does the transform run from output to input?
2. With $`s = 0.5`$ and $`t_x = t_y = 0`$, which part of the image do you get?
3. How would you change STN for a leaf with many separate spots?

*The equations and reported results on this page were checked against the paper on 2026-12-23. The publication venue comes from general knowledge.*
