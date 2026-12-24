# Attention Mechanisms: A Living List

A tracked list of attention mechanisms for **language models** and **computer vision**, grouped by what each one changes.

**[Read the web version](https://subhamdivakar.com/attention-timeline/mechanisms/)**: search, filter and compare every mechanism, next to a [timeline of the papers](https://subhamdivakar.com/attention-timeline/).

**Last updated:** 2026-12-24 | **Last checked for new papers:** 2026-12-23

<!-- counts -->**80 mechanisms:** 4 shared basics, 35 LLM, 41 CV<!-- /counts -->

**Contents:** [Core attention](#core-attention-and-where-it-appears) | [How to study them](#how-to-study-them) | [Detailed guides](#detailed-guides) | [Inbox](#inbox-new-papers-to-triage) | [Shared basics](#1-shared-basics) | [LLM](#2-llm-domain) | [CV](#3-cv-domain) | [Related reading](#4-related-reading) | [How this repo works](#5-how-this-repo-works) | [Check log](#6-check-log)

## Core attention, and where it appears

Core attention compares a **query** with every **key**, turns the scores into weights that sum to 1, and averages the **values**:

```math
\text{Attention}(Q, K, V) = \text{softmax} \left( \frac{Q K^T}{\sqrt{d_k}} \right) V
```

![Anatomy of core attention](../details/core/images/core-attention.svg)

Many modules called "attention" do not contain it. Of the 80 mechanisms here:

| Core attention? | Count | Meaning | Examples |
|---|---|---|---|
| **Yes** | 41 | Fully present. What changes is who takes part, or what is added around it | ViT, Swin, GQA, Longformer |
| **Changed** | 24 | Recognisable, but one step is replaced | Differential, Linear Transformer, XCiT |
| **Gate** | 14 | Learned weights rescale the input. Nothing is matched | SE, CBAM, GAM, ECA |
| **No** | 1 | No attention weights at all | Spatial Transformer |

**Read more:** [the full math of core attention, and which part each family changes](../details/core/2026-12-23-scaled-dot-product.md).

## How to study them

For each mechanism, answer five questions:

1. What are the queries, keys and values?
2. How is similarity scored?
3. How are the scores normalised?
4. Which tokens can interact?
5. What does it cost?

Most new mechanisms change only one or two of these answers. **[See the answers for all 80 side by side](../details/2026-12-23-five-questions.md).** Each guide also answers them on its own page.

## Detailed guides

**Every mechanism in the tables below has its own page**, linked in the Guide column, with the idea, diagrams, math, the five answers, and where core attention is present. Many include tested PyTorch code. The last line of each page says whether its equations have been checked against the paper.

These five go deeper, with worked examples and full results:

| Guide | What it does | Core equation | Weights for C = 256 |
|---|---|---|---|
| [**SE-Net**](../details/cv/2026-12-23-se-net.md) | Scores each channel | $`s = \sigma(W_2 \, \delta(W_1 z))`$ | 8,192 |
| [**CBAM**](../details/cv/2026-12-23-cbam.md) | [Channel](../details/cv/2026-12-23-cbam.md#part-1-channel-attention), then [spatial](../details/cv/2026-12-23-cbam.md#part-2-spatial-attention) | $`F'' = M_s(F') \otimes F', \; F' = M_c(F) \otimes F`$ | 8,290 |
| [**Spatial Transformer**](../details/cv/2026-12-23-spatial-transformer.md) | Crops, rotates or scales the input | $`(x^s, y^s)^T = A_\theta \, (x^t, y^t, 1)^T`$ | Your choice |
| [**GAM**](../details/cv/2026-12-23-gam.md) | CBAM's order without pooling | $`F_3 = M_s(F_2) \otimes F_2, \; F_2 = M_c(F_1) \otimes F_1`$ | 409,600 |
| [**Non-local**](../details/cv/2026-12-23-non-local.md) | Relates every pair of positions | $`z = W_z \, \text{softmax}(\Theta \Phi^T) \, G + x`$ | 131,072 |

Weight counts use a reduction ratio of 16 where it applies, and leave out bias terms and batch norm.

![What the attention weights look like](../details/cv/images/comparison.svg)

**Suggested order:** [core attention](../details/core/2026-12-23-scaled-dot-product.md), SE-Net, CBAM, Non-local, [ViT](../details/cv/2026-12-23-vit.md), then [Swin](../details/cv/2026-12-23-swin.md).

## How to read the tables

- **Read:** `[ ]` not started, `[~]` reading, `[x]` read, `[c]` read and coded
- **Check:** `ok` = the arXiv ID was matched to the paper online; `?` = not confirmed yet, so check it before citing
- **Year:** first posted on arXiv, which can be earlier than the conference year
- **Core attention?** `Yes`, `Changed`, `Gate` or `No`, as explained [above](#core-attention-and-where-it-appears)
- **Guide:** link to the detailed page
- New papers land in the **Inbox** first and move into a family table once they prove worth keeping.

## Inbox: new papers to triage

| Found | Paper | ID | Domain | What changes | Status | Keep? |
|---|---|---|---|---|---|---|
| 2026-12-23 | Affine-Scaled Attention | [2602.23057](https://arxiv.org/abs/2602.23057) | LLM | Rescales softmax weights and adds a bias | Preprint | |
| 2026-12-23 | Switch Attention | [2603.26380](https://arxiv.org/abs/2603.26380) | LLM | Routes between full and sliding-window attention | Preprint | |
| 2026-12-23 | Keyless Attention | [2606.21848](https://arxiv.org/abs/2606.21848) | LLM | Drops keys; scores queries against values | Preprint | |
| 2026-12-23 | Laplacian Heads | [2602.09297](https://arxiv.org/abs/2602.09297) | General | Heads that smooth token representations | Preprint | |
| 2026-12-23 | MirrorLA | [2602.04346](https://arxiv.org/abs/2602.04346) | CV | Linear attention for vision | Preprint | |
| 2026-12-23 | SVDA for ViTs | [2602.10994](https://arxiv.org/abs/2602.10994) | CV | SVD-inspired, interpretable attention | Preprint | |
| 2026-12-23 | MiniMax Sparse Attention 2 | [2612.07395](https://arxiv.org/abs/2612.07395) | LLM | Sparse attention for long context | Preprint | |

"Preprint" here means no venue was seen in the search result. Descriptions come from abstracts or search excerpts, so check before citing.

## 1. Shared basics

| Read | Mechanism | Year | ID | Check | Core change | Core attention? | Guide |
|---|---|---|---|---|---|---|---|
| [ ] | Additive (Bahdanau) | 2014 | [1409.0473](https://arxiv.org/abs/1409.0473) | ? | Small network scores each pair | Changed | [Open](../details/core/2026-12-23-additive-attention.md) |
| [ ] | Soft vs hard (Show, Attend and Tell) | 2015 | [1502.03044](https://arxiv.org/abs/1502.03044) | ? | Weighted average vs picking one location | Changed | [Open](../details/core/2026-12-23-soft-hard-attention.md) |
| [ ] | Global vs local (Luong) | 2015 | [1508.04025](https://arxiv.org/abs/1508.04025) | ? | All source words vs a window | Changed | [Open](../details/core/2026-12-23-luong-attention.md) |
| [ ] | Scaled dot-product, multi-head | 2017 | [1706.03762](https://arxiv.org/abs/1706.03762) | ? | The modern standard | Yes | [Open](../details/core/2026-12-23-scaled-dot-product.md) |


## 2. LLM domain

| Read | Family | Mechanism | Year | ID | Check | Core change | Core attention? | Guide |
|---|---|---|---|---|---|---|---|---|
| [ ] | Shared KV | Multi-Query (MQA) | 2019 | [1911.02150](https://arxiv.org/abs/1911.02150) | ? | One key/value head for all queries | Yes | [Open](../details/llm/2026-12-23-mqa.md) |
| [ ] | Shared KV | Grouped-Query (GQA) | 2023 | [2305.13245](https://arxiv.org/abs/2305.13245) | ? | Query groups share a key/value head | Yes | [Open](../details/llm/2026-12-23-gqa.md) |
| [ ] | Shared KV | Multi-Head Latent (MLA) | 2024 | [2405.04434](https://arxiv.org/abs/2405.04434) | ok | Compresses keys and values to a latent | Yes | [Open](../details/llm/2026-12-23-mla.md) |
| [ ] | Fixed sparse | Sparse Transformer | 2019 | [1904.10509](https://arxiv.org/abs/1904.10509) | ? | Strided patterns | Yes | [Open](../details/llm/2026-12-23-sparse-transformer.md) |
| [ ] | Fixed sparse | Longformer | 2020 | [2004.05150](https://arxiv.org/abs/2004.05150) | ? | Window plus a few global tokens | Yes | [Open](../details/llm/2026-12-23-longformer.md) |
| [ ] | Fixed sparse | BigBird | 2020 | [2007.14062](https://arxiv.org/abs/2007.14062) | ? | Window, global and random links | Yes | [Open](../details/llm/2026-12-23-bigbird.md) |
| [ ] | Learned sparse | Reformer | 2020 | [2001.04451](https://arxiv.org/abs/2001.04451) | ? | Hashing finds similar tokens | Yes | [Open](../details/llm/2026-12-23-reformer.md) |
| [ ] | Learned sparse | Routing Transformer | 2020 | [2003.05997](https://arxiv.org/abs/2003.05997) | ? | Clusters tokens, attends within a cluster | Yes | [Open](../details/llm/2026-12-23-routing-transformer.md) |
| [ ] | Learned sparse | Native Sparse Attention (NSA) | 2025 | [2502.11089](https://arxiv.org/abs/2502.11089) | ok | Trainable, hardware-aligned sparsity | Yes | [Open](../details/llm/2026-12-23-nsa.md) |
| [ ] | Learned sparse | MoBA | 2025 | [2502.13189](https://arxiv.org/abs/2502.13189) | ok | Routes queries to blocks | Yes | [Open](../details/llm/2026-12-23-moba.md) |
| [ ] | Learned sparse | DeepSeek Sparse Attention (V3.2) | 2025 | [2512.02556](https://arxiv.org/abs/2512.02556) | ok | Light indexer picks top-k tokens | Yes | [Open](../details/llm/2026-12-23-deepseek-sparse-attention.md) |
| [ ] | Learned sparse | Compressed Sparse Attention (DeepSeek-V4) | 2026 | [2606.19348](https://arxiv.org/abs/2606.19348) | ok | Compresses the KV cache, then selects top-k | Yes | [Open](../details/llm/2026-12-23-compressed-sparse-attention.md) |
| [ ] | Linear | Linformer | 2020 | [2006.04768](https://arxiv.org/abs/2006.04768) | ? | Low-rank projection of keys and values | Yes | [Open](../details/llm/2026-12-23-linformer.md) |
| [ ] | Linear | Linear Transformer | 2020 | [2006.16236](https://arxiv.org/abs/2006.16236) | ? | Kernel feature map replaces softmax | Changed | [Open](../details/llm/2026-12-23-linear-transformer.md) |
| [ ] | Linear | Performer | 2020 | [2009.14794](https://arxiv.org/abs/2009.14794) | ? | Random features approximate softmax | Changed | [Open](../details/llm/2026-12-23-performer.md) |
| [ ] | Linear | Nystromformer | 2021 | [2102.03902](https://arxiv.org/abs/2102.03902) | ? | Landmark approximation | Changed | [Open](../details/llm/2026-12-23-nystromformer.md) |
| [ ] | Recurrent linear | RWKV | 2023 | [2305.13048](https://arxiv.org/abs/2305.13048) | ? | RNN-style time mixing | Changed | [Open](../details/llm/2026-12-23-rwkv.md) |
| [ ] | Recurrent linear | RetNet | 2023 | [2307.08621](https://arxiv.org/abs/2307.08621) | ? | Retention with exponential decay | Changed | [Open](../details/llm/2026-12-23-retnet.md) |
| [ ] | Recurrent linear | Gated Linear Attention | 2023 | [2312.06635](https://arxiv.org/abs/2312.06635) | ok | Data-dependent forgetting | Changed | [Open](../details/llm/2026-12-23-gated-linear-attention.md) |
| [ ] | Recurrent linear | DeltaNet | 2024 | [2406.06484](https://arxiv.org/abs/2406.06484) | ok | Delta-rule memory update | Changed | [Open](../details/llm/2026-12-23-deltanet.md) |
| [ ] | Recurrent linear | Kimi Delta Attention (Kimi Linear) | 2025 | [2510.26692](https://arxiv.org/abs/2510.26692) | ok | Refines Gated DeltaNet; hybrid with full attention | Changed | [Open](../details/llm/2026-12-23-kimi-delta-attention.md) |
| [ ] | Softmax replacement | Sparsemax | 2016 | [1602.02068](https://arxiv.org/abs/1602.02068) | ? | Exact zero weights | Changed | [Open](../details/llm/2026-12-23-sparsemax.md) |
| [ ] | Softmax replacement | Entmax | 2019 | [1905.05702](https://arxiv.org/abs/1905.05702) | ? | Family between softmax and sparsemax | Changed | [Open](../details/llm/2026-12-23-entmax.md) |
| [ ] | Head / output | Talking-Heads | 2020 | [2003.02436](https://arxiv.org/abs/2003.02436) | ? | Mixes heads before and after softmax | Yes | [Open](../details/llm/2026-12-23-talking-heads.md) |
| [ ] | Head / output | Differential Transformer | 2024 | [2410.05258](https://arxiv.org/abs/2410.05258) | ok | Subtracts two softmax maps | Changed | [Open](../details/llm/2026-12-23-differential-transformer.md) |
| [ ] | Head / output | Gated Attention | 2025 | [2505.06708](https://arxiv.org/abs/2505.06708) | ok | Sigmoid gate on each head's output | Yes | [Open](../details/llm/2026-12-23-gated-attention.md) |
| [ ] | Head / output | QUEST | 2026 | [2604.00199](https://arxiv.org/abs/2604.00199) | ok | Normalizes only the keys | Changed | [Open](../details/llm/2026-12-23-quest.md) |
| [ ] | Higher-order | Poly-attention | 2026 | [2602.02422](https://arxiv.org/abs/2602.02422) | ok | Goes beyond pairwise interactions | Changed | [Open](../details/llm/2026-12-23-poly-attention.md) |
| [ ] | Position | Relative position (Shaw) | 2018 | [1803.02155](https://arxiv.org/abs/1803.02155) | ? | Learned relative offsets | Yes | [Open](../details/llm/2026-12-23-relative-position.md) |
| [ ] | Position | RoPE | 2021 | [2104.09864](https://arxiv.org/abs/2104.09864) | ? | Rotates queries and keys | Yes | [Open](../details/llm/2026-12-23-rope.md) |
| [ ] | Position | ALiBi | 2021 | [2108.12409](https://arxiv.org/abs/2108.12409) | ? | Linear distance penalty | Yes | [Open](../details/llm/2026-12-23-alibi.md) |
| [ ] | Long memory | Transformer-XL | 2019 | [1901.02860](https://arxiv.org/abs/1901.02860) | ? | Carries over previous segments | Yes | [Open](../details/llm/2026-12-23-transformer-xl.md) |
| [ ] | Long memory | Memorizing Transformers | 2022 | [2203.08913](https://arxiv.org/abs/2203.08913) | ok | Looks up stored keys and values | Yes | [Open](../details/llm/2026-12-23-memorizing-transformers.md) |
| [ ] | Long memory | Infini-attention | 2024 | [2404.07143](https://arxiv.org/abs/2404.07143) | ok | Adds a compressive memory | Yes | [Open](../details/llm/2026-12-23-infini-attention.md) |
| [ ] | Across depth | Attention Residuals | 2026 | [2603.15031](https://arxiv.org/abs/2603.15031) | ok | Attends over earlier layers' outputs | Yes | [Open](../details/llm/2026-12-23-attention-residuals.md) |


## 3. CV domain

| Read | Family | Mechanism | Year | ID | Check | Core change | Core attention? | Guide |
|---|---|---|---|---|---|---|---|---|
| [ ] | Channel | SE-Net | 2017 | [1709.01507](https://arxiv.org/abs/1709.01507) | ok | Squeeze, then reweight channels | Gate | [Open](../details/cv/2026-12-23-se-net.md) |
| [ ] | Channel | GSoP | 2018 | [1811.12006](https://arxiv.org/abs/1811.12006) | ok | Second-order channel statistics | Gate | [Open](../details/cv/2026-12-23-gsop.md) |
| [ ] | Channel | SK-Net | 2019 | [1903.06586](https://arxiv.org/abs/1903.06586) | ? | Selects between kernel sizes | Gate | [Open](../details/cv/2026-12-23-sk-net.md) |
| [ ] | Channel | ECA-Net | 2019 | [1910.03151](https://arxiv.org/abs/1910.03151) | ok | 1D convolution over channels | Gate | [Open](../details/cv/2026-12-23-eca-net.md) |
| [ ] | Channel | FcaNet | 2020 | [2012.11879](https://arxiv.org/abs/2012.11879) | ok | Frequency components, not only the mean | Gate | [Open](../details/cv/2026-12-23-fcanet.md) |
| [ ] | Spatial | Spatial Transformer Network | 2015 | [1506.02025](https://arxiv.org/abs/1506.02025) | ok | Learned geometric transform | No | [Open](../details/cv/2026-12-23-spatial-transformer.md) |
| [ ] | Spatial | Attention U-Net (medical) | 2018 | [1804.03999](https://arxiv.org/abs/1804.03999) | ok | Gates on skip connections | Gate | [Open](../details/cv/2026-12-23-attention-unet.md) |
| [ ] | Channel + spatial | BAM | 2018 | [1807.06514](https://arxiv.org/abs/1807.06514) | ? | Parallel branches | Gate | [Open](../details/cv/2026-12-23-bam.md) |
| [ ] | Channel + spatial | CBAM | 2018 | [1807.06521](https://arxiv.org/abs/1807.06521) | ok | Channel, then spatial | Gate | [Open](../details/cv/2026-12-23-cbam.md) |
| [ ] | Channel + spatial | DANet | 2018 | [1809.02983](https://arxiv.org/abs/1809.02983) | ok | Self-attention on both axes | Yes | [Open](../details/cv/2026-12-23-danet.md) |
| [ ] | Channel + spatial | Triplet Attention | 2020 | [2010.03045](https://arxiv.org/abs/2010.03045) | ok | Rotates the tensor to mix dimensions | Gate | [Open](../details/cv/2026-12-23-triplet-attention.md) |
| [ ] | Channel + spatial | Coordinate Attention | 2021 | [2103.02907](https://arxiv.org/abs/2103.02907) | ok | Pools height and width separately | Gate | [Open](../details/cv/2026-12-23-coordinate-attention.md) |
| [ ] | Channel + spatial | SimAM | 2021 | ICML 2021, no ID recorded | ? | Parameter-free energy function | Gate | [Open](../details/cv/2026-12-23-simam.md) |
| [ ] | Channel + spatial | GAM (Global Attention Mechanism) | 2021 | [2112.05561](https://arxiv.org/abs/2112.05561) | ok | Keeps channel-spatial interaction information | Gate | [Open](../details/cv/2026-12-23-gam.md) |
| [ ] | Channel + spatial | EMA | 2023 | [2305.13563](https://arxiv.org/abs/2305.13563) | ok | Multi-scale, cross-spatial learning | Gate | [Open](../details/cv/2026-12-23-ema.md) |
| [ ] | Global context | Non-local | 2017 | [1711.07971](https://arxiv.org/abs/1711.07971) | ok | Self-attention over pixels | Yes | [Open](../details/cv/2026-12-23-non-local.md) |
| [ ] | Global context | CCNet | 2018 | [1811.11721](https://arxiv.org/abs/1811.11721) | ok | Criss-cross row and column | Yes | [Open](../details/cv/2026-12-23-ccnet.md) |
| [ ] | Global context | GCNet | 2019 | [1904.11492](https://arxiv.org/abs/1904.11492) | ok | Simplified non-local plus SE | Changed | [Open](../details/cv/2026-12-23-gcnet.md) |
| [ ] | Global self-attention | ViT | 2020 | [2010.11929](https://arxiv.org/abs/2010.11929) | ok | All patches attend to all patches | Yes | [Open](../details/cv/2026-12-23-vit.md) |
| [ ] | Global self-attention | CaiT | 2021 | [2103.17239](https://arxiv.org/abs/2103.17239) | ok | Separate class-attention layers | Yes | [Open](../details/cv/2026-12-23-cait.md) |
| [ ] | Window | Swin | 2021 | [2103.14030](https://arxiv.org/abs/2103.14030) | ok | Shifted windows | Yes | [Open](../details/cv/2026-12-23-swin.md) |
| [ ] | Window | Twins | 2021 | [2104.13840](https://arxiv.org/abs/2104.13840) | ok | Local, then subsampled global | Yes | [Open](../details/cv/2026-12-23-twins.md) |
| [ ] | Window | Focal | 2021 | [2107.00641](https://arxiv.org/abs/2107.00641) | ? | Fine nearby, coarse far away | Yes | [Open](../details/cv/2026-12-23-focal-transformer.md) |
| [ ] | Window | CSWin | 2021 | [2107.00652](https://arxiv.org/abs/2107.00652) | ok | Cross-shaped stripes | Yes | [Open](../details/cv/2026-12-23-cswin.md) |
| [ ] | Window | MaxViT | 2022 | [2204.01697](https://arxiv.org/abs/2204.01697) | ok | Block plus grid attention | Yes | [Open](../details/cv/2026-12-23-maxvit.md) |
| [ ] | Window | Krause Attention | 2026 | [2602.11534](https://arxiv.org/abs/2602.11534) | ok | Distance-based, local top-k normalization | Changed | [Open](../details/cv/2026-12-23-krause-attention.md) |
| [ ] | Axial | Axial-DeepLab | 2020 | [2003.07853](https://arxiv.org/abs/2003.07853) | ? | Rows, then columns | Yes | [Open](../details/cv/2026-12-23-axial-deeplab.md) |
| [ ] | Reduced KV | PVT | 2021 | [2102.12122](https://arxiv.org/abs/2102.12122) | ok | Downsamples keys and values | Yes | [Open](../details/cv/2026-12-23-pvt.md) |
| [ ] | Deformable / routed | Deformable DETR | 2020 | [2010.04159](https://arxiv.org/abs/2010.04159) | ok | Learned sampling points | Changed | [Open](../details/cv/2026-12-23-deformable-detr.md) |
| [ ] | Deformable / routed | DAT | 2022 | [2201.00520](https://arxiv.org/abs/2201.00520) | ok | Deformable attention backbone | Yes | [Open](../details/cv/2026-12-23-dat.md) |
| [ ] | Deformable / routed | BiFormer | 2023 | [2303.08810](https://arxiv.org/abs/2303.08810) | ok | Region routing, then token attention | Yes | [Open](../details/cv/2026-12-23-biformer.md) |
| [ ] | Channel self-attention | XCiT | 2021 | [2106.09681](https://arxiv.org/abs/2106.09681) | ok | Attends over channel covariance | Changed | [Open](../details/cv/2026-12-23-xcit.md) |
| [ ] | Channel self-attention | DaViT | 2022 | [2204.03645](https://arxiv.org/abs/2204.03645) | ok | Alternates spatial and channel | Yes | [Open](../details/cv/2026-12-23-davit.md) |
| [ ] | Linear | Focused Linear (FLatten) | 2023 | [2308.00442](https://arxiv.org/abs/2308.00442) | ok | Sharpens linear attention | Changed | [Open](../details/cv/2026-12-23-focused-linear-attention.md) |
| [ ] | Linear | Agent Attention | 2023 | [2312.08874](https://arxiv.org/abs/2312.08874) | ok | Agent tokens sit between queries and keys | Yes | [Open](../details/cv/2026-12-23-agent-attention.md) |
| [ ] | Differential | Visual-Contrast Attention | 2025 | [2511.00833](https://arxiv.org/abs/2511.00833) | ok | Linear differential attention for ViTs | Changed | [Open](../details/cv/2026-12-23-visual-contrast-attention.md) |
| [ ] | Sparse softmax | Entmax-1.5 ViT | 2026 | [2605.23868](https://arxiv.org/abs/2605.23868) | ok | Swaps softmax for entmax-1.5 | Changed | [Open](../details/cv/2026-12-23-entmax-vit.md) |
| [ ] | Large kernel | VAN | 2022 | [2202.09741](https://arxiv.org/abs/2202.09741) | ? | Attention maps from convolutions | Gate | [Open](../details/cv/2026-12-23-van.md) |
| [ ] | Object / mask | Slot Attention | 2020 | [2006.15055](https://arxiv.org/abs/2006.15055) | ok | Slots compete for pixels | Changed | [Open](../details/cv/2026-12-23-slot-attention.md) |
| [ ] | Object / mask | Mask2Former | 2021 | [2112.01527](https://arxiv.org/abs/2112.01527) | ? | Cross-attention inside predicted masks | Yes | [Open](../details/cv/2026-12-23-mask2former.md) |
| [ ] | Video | TimeSformer | 2021 | [2102.05095](https://arxiv.org/abs/2102.05095) | ? | Splits space and time | Yes | [Open](../details/cv/2026-12-23-timesformer.md) |



## 4. Related reading

| Read | Paper | ID | Check | Why it matters |
|---|---|---|---|---|
| [ ] | Pruning as a Lens: head roles in ViTs | [2608.00264](https://arxiv.org/abs/2608.00264) | ok | Maps and groups individual attention heads |
| [ ] | Do All ViTs Need Registers? | [2603.25803](https://arxiv.org/abs/2603.25803) | ok | Heatmap artifacts |
| [ ] | Single-Block Recurrence in ViTs | [2605.10661](https://arxiv.org/abs/2605.10661) | ok | One shared block applied repeatedly |
| [ ] | LoopViT | [2602.02156](https://arxiv.org/abs/2602.02156) | ok | Looped ViT for visual reasoning |
| [ ] | LoopCoder-v2 | [2606.18023](https://arxiv.org/abs/2606.18023) | ok | Two loops help, three hurt |
| [ ] | Looped Transformers survey | [2612.21644](https://arxiv.org/abs/2612.21644) | ok | Map of the looping literature |
| [ ] | Efficient Attention survey | [2507.19595](https://arxiv.org/abs/2507.19595) | ok | Map of sparse and linear attention |
| [ ] | Attention Sink survey | [2604.10098](https://arxiv.org/abs/2604.10098) | ok | Sinks and how to reduce them |

## 5. How this repo works

| Path | Holds |
|---|---|
| `README.md` | Copy of the newest snapshot; do not edit it directly |
| `snapshots/` | Dated versions of this full list |
| `updates/` | Dated report from each check for new papers |
| `details/` | A dated guide for each mechanism, in `core/`, `llm/` and `cv/`, plus the five-question comparison |
| `notes/` | Dated reading notes, starting with a [template](../notes/2026-12-23-notes-template.md) |
| `scripts/publish.py` | Checks the newest snapshot and publishes it as the README, then rebuilds the web version |
| `scripts/build_web.py`, `web/` | Build the [web version](https://subhamdivakar.com/attention-timeline/mechanisms/) from the snapshot and guides |
| `plans/` | Dated plans for work on the repo itself |

To change the list, edit the newest file in `snapshots/`, then run `python scripts/publish.py`. The [web version note](../notes/2026-12-24-web-version.md) covers putting the result on the site.

## 6. Check log

| Date | Papers added | Report |
|---|---|---|
| 2026-12-23 | 7 to Inbox | [First version, plus guides for all 80 mechanisms](../updates/2026-12-23-update.md) |
| 2026-12-24 | 0 | [15 vision guides checked against their papers](../updates/2026-12-24-update.md) |
