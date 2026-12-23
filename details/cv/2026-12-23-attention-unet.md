# Attention U-Net (medical)

[Back to the full list](../../README.md#3-cv-domain) | Domain: computer vision | Written: 2026-12-23

## The idea

U-Net copies early features straight to the decoder, including irrelevant background. A gate uses the decoder's knowledge to mask that copy.

![Attention U-Net (medical)](images/attention-unet.svg)

## Paper

| | |
|---|---|
| Title | [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999) |
| Authors | Ozan Oktay et al. |
| Published | MIDL 2018 |

## The math

```math
q_i = \psi^T \, \delta \big( W_x x_i + W_g g_i + b_g \big) + b_\psi
```

```math
\alpha_i = \sigma ( q_i ), \qquad \hat{x}_i = \alpha_i \, x_i
```

**Reading it:** $`x_i`$ is the skip feature and $`g_i`$ the coarser decoder signal at the matching position. $`\delta`$ is ReLU and $`\sigma`$ a sigmoid. In the paper, $`x`$ is first downsampled to the size of $`g`$, and the finished map is then upsampled back by interpolation.

## The five questions

| Question | Answer |
|---|---|
| 1. What are the queries, keys and values? | Decoder signal g acts like a query and skip feature x like a key, but only at the same position |
| 2. How is similarity scored? | Additive: a small network on x + g |
| 3. How are the scores normalised? | Sigmoid per position |
| 4. Which tokens can interact? | Each position is judged alone, with context from g |
| 5. What does it cost? | A few 1 × 1 convolutions; linear in positions |

![Which tokens can interact](../patterns/gate2d.svg)

## Where is core attention here?

**No, only a gate.** Closest to core attention among the gates. The additive score is [Bahdanau's](../core/2026-12-23-additive-attention.md), but each position is scored alone and values are never mixed.

Compare with the [core attention page](../core/2026-12-23-scaled-dot-product.md).

## PyTorch code

```python
class AttentionGate(nn.Module):
    """x: skip features. g: decoder signal, already resized to match x."""
    def __init__(self, cx, cg, hidden):
        super().__init__()
        self.wx = nn.Conv2d(cx, hidden, 1, bias=False)
        self.wg = nn.Conv2d(cg, hidden, 1)
        self.psi = nn.Conv2d(hidden, 1, 1)

    def forward(self, x, g):
        alpha = torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g))))
        return x * alpha
```

The code assumes `import math`, `import torch`, `import torch.nn as nn` and `import torch.nn.functional as F`. It shows the core step only, and for simplicity it resizes g to match x, while the paper does the reverse.

## Results from the paper

Pancreas segmentation in CT, Dice score.

| Training / test scans | U-Net | Attention U-Net |
|---|---|---|
| 120 / 30 | 0.814 | **0.840** |
| 30 / 120 | 0.741 | **0.767** |

A larger U-Net (10.40M parameters) reached only 0.825, while the Attention U-Net has 6.40M. **This is the control to copy:** it shows that the gain does not come from size alone. The authors chose a sigmoid because softmax gave sparser maps and trained worse.

## Strengths and weaknesses

**Strengths**
- Focuses on small organs without a separate detector.
- Easy to view as a mask.

**Weaknesses**
- Cannot relate distant regions.
- A wrong decoder signal can hide real structures.

*The equations and reported results on this page were checked against the paper on 2026-12-24.*
