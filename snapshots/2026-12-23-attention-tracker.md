# Attention Mechanisms: A Living List

A tracked list of attention mechanisms for **language models** and **computer vision**, grouped by what each one changes.

**Last updated:** 2026-12-23 | **Last checked for new papers:** 2026-12-23

<!-- counts -->**80 mechanisms:** 4 shared basics, 35 LLM, 41 CV<!-- /counts -->

**Contents:** [Detailed guides](#detailed-guides) | [Inbox](#inbox-new-papers-to-triage) | [Shared basics](#1-shared-basics) | [LLM](#2-llm-domain) | [CV](#3-cv-domain) | [Related reading](#4-related-reading) | [How this repo works](#5-how-this-repo-works) | [Check log](#6-check-log)

## Detailed guides

Each guide has the paper details, diagrams, full math, a worked example, tested PyTorch code, results and honest weaknesses.

| Guide | What it does | Core equation | Weights for C = 256 |
|---|---|---|---|
| [**SE-Net**](../details/cv/2026-12-23-se-net.md) | Scores each channel | $`s = \sigma(W_2 \, \delta(W_1 z))`$ | 8,192 |
| [**CBAM**](../details/cv/2026-12-23-cbam.md) | [Channel](../details/cv/2026-12-23-cbam.md#part-1-channel-attention), then [spatial](../details/cv/2026-12-23-cbam.md#part-2-spatial-attention) | $`F'' = M_s(F') \otimes F', \; F' = M_c(F) \otimes F`$ | 8,290 |
| [**Spatial Transformer**](../details/cv/2026-12-23-spatial-transformer.md) | Crops, rotates or scales the input | $`(x^s, y^s)^T = A_\theta \, (x^t, y^t, 1)^T`$ | Your choice |
| [**GAM**](../details/cv/2026-12-23-gam.md) | CBAM's order without pooling | $`F_3 = M_s(F_2) \otimes F_2, \; F_2 = M_c(F_1) \otimes F_1`$ | 409,600 |
| [**Non-local**](../details/cv/2026-12-23-non-local.md) | Relates every pair of positions | $`z = W_z \, \text{softmax}(\Theta \Phi^T) \, G + x`$ | 131,072 |

Weight counts use a reduction ratio of 16 where it applies, and leave out bias terms and batch norm.

![What the attention weights look like](../details/cv/images/comparison.svg)

**Suggested order:** SE-Net, CBAM, GAM, Non-local, then Spatial Transformer.

## How to read the tables

- **Read:** `[ ]` not started, `[~]` reading, `[x]` read, `[c]` read and coded
- **Check:** `ok` = the arXiv ID was matched to the paper online; `?` = not confirmed yet, so check it before citing
- **Year:** first posted on arXiv, which can be earlier than the conference year
- **Guide:** link to a detailed page, where one exists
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

| Read | Mechanism | Year | ID | Check | Core change |
|---|---|---|---|---|---|
| [ ] | Additive (Bahdanau) | 2014 | [1409.0473](https://arxiv.org/abs/1409.0473) | ? | Small network scores each pair |
| [ ] | Soft vs hard (Show, Attend and Tell) | 2015 | [1502.03044](https://arxiv.org/abs/1502.03044) | ? | Weighted average vs picking one location |
| [ ] | Global vs local (Luong) | 2015 | [1508.04025](https://arxiv.org/abs/1508.04025) | ? | All source words vs a window |
| [ ] | Scaled dot-product, multi-head | 2017 | [1706.03762](https://arxiv.org/abs/1706.03762) | ? | The modern standard |

## 2. LLM domain

| Read | Family | Mechanism | Year | ID | Check | Core change |
|---|---|---|---|---|---|---|
| [ ] | Shared KV | Multi-Query (MQA) | 2019 | [1911.02150](https://arxiv.org/abs/1911.02150) | ? | One key/value head for all queries |
| [ ] | Shared KV | Grouped-Query (GQA) | 2023 | [2305.13245](https://arxiv.org/abs/2305.13245) | ? | Query groups share a key/value head |
| [ ] | Shared KV | Multi-Head Latent (MLA) | 2024 | [2405.04434](https://arxiv.org/abs/2405.04434) | ? | Compresses keys and values to a latent |
| [ ] | Fixed sparse | Sparse Transformer | 2019 | [1904.10509](https://arxiv.org/abs/1904.10509) | ? | Strided patterns |
| [ ] | Fixed sparse | Longformer | 2020 | [2004.05150](https://arxiv.org/abs/2004.05150) | ? | Window plus a few global tokens |
| [ ] | Fixed sparse | BigBird | 2020 | [2007.14062](https://arxiv.org/abs/2007.14062) | ? | Window, global and random links |
| [ ] | Learned sparse | Reformer | 2020 | [2001.04451](https://arxiv.org/abs/2001.04451) | ? | Hashing finds similar tokens |
| [ ] | Learned sparse | Routing Transformer | 2020 | [2003.05997](https://arxiv.org/abs/2003.05997) | ? | Clusters tokens, attends within a cluster |
| [ ] | Learned sparse | Native Sparse Attention (NSA) | 2025 | [2502.11089](https://arxiv.org/abs/2502.11089) | ? | Trainable, hardware-aligned sparsity |
| [ ] | Learned sparse | MoBA | 2025 | [2502.13189](https://arxiv.org/abs/2502.13189) | ? | Routes queries to blocks |
| [ ] | Learned sparse | DeepSeek Sparse Attention (V3.2) | 2025 | [2512.02556](https://arxiv.org/abs/2512.02556) | ok | Light indexer picks top-k tokens |
| [ ] | Learned sparse | Compressed Sparse Attention (DeepSeek-V4) | 2026 | [2606.19348](https://arxiv.org/abs/2606.19348) | ok | Compresses the KV cache, then selects top-k |
| [ ] | Linear | Linformer | 2020 | [2006.04768](https://arxiv.org/abs/2006.04768) | ? | Low-rank projection of keys and values |
| [ ] | Linear | Linear Transformer | 2020 | [2006.16236](https://arxiv.org/abs/2006.16236) | ? | Kernel feature map replaces softmax |
| [ ] | Linear | Performer | 2020 | [2009.14794](https://arxiv.org/abs/2009.14794) | ? | Random features approximate softmax |
| [ ] | Linear | Nystromformer | 2021 | [2102.03902](https://arxiv.org/abs/2102.03902) | ? | Landmark approximation |
| [ ] | Recurrent linear | RWKV | 2023 | [2305.13048](https://arxiv.org/abs/2305.13048) | ? | RNN-style time mixing |
| [ ] | Recurrent linear | RetNet | 2023 | [2307.08621](https://arxiv.org/abs/2307.08621) | ? | Retention with exponential decay |
| [ ] | Recurrent linear | Gated Linear Attention | 2023 | [2312.06635](https://arxiv.org/abs/2312.06635) | ? | Data-dependent forgetting |
| [ ] | Recurrent linear | DeltaNet | 2024 | [2406.06484](https://arxiv.org/abs/2406.06484) | ? | Delta-rule memory update |
| [ ] | Recurrent linear | Kimi Delta Attention (Kimi Linear) | 2025 | [2510.26692](https://arxiv.org/abs/2510.26692) | ok | Refines Gated DeltaNet; hybrid with full attention |
| [ ] | Softmax replacement | Sparsemax | 2016 | [1602.02068](https://arxiv.org/abs/1602.02068) | ? | Exact zero weights |
| [ ] | Softmax replacement | Entmax | 2019 | [1905.05702](https://arxiv.org/abs/1905.05702) | ? | Family between softmax and sparsemax |
| [ ] | Head / output | Talking-Heads | 2020 | [2003.02436](https://arxiv.org/abs/2003.02436) | ? | Mixes heads before and after softmax |
| [ ] | Head / output | Differential Transformer | 2024 | [2410.05258](https://arxiv.org/abs/2410.05258) | ok | Subtracts two softmax maps |
| [ ] | Head / output | Gated Attention | 2025 | [2505.06708](https://arxiv.org/abs/2505.06708) | ok | Sigmoid gate on each head's output |
| [ ] | Head / output | QUEST | 2026 | [2604.00199](https://arxiv.org/abs/2604.00199) | ok | Normalizes only the keys |
| [ ] | Higher-order | Poly-attention | 2026 | [2602.02422](https://arxiv.org/abs/2602.02422) | ok | Goes beyond pairwise interactions |
| [ ] | Position | Relative position (Shaw) | 2018 | [1803.02155](https://arxiv.org/abs/1803.02155) | ? | Learned relative offsets |
| [ ] | Position | RoPE | 2021 | [2104.09864](https://arxiv.org/abs/2104.09864) | ? | Rotates queries and keys |
| [ ] | Position | ALiBi | 2021 | [2108.12409](https://arxiv.org/abs/2108.12409) | ? | Linear distance penalty |
| [ ] | Long memory | Transformer-XL | 2019 | [1901.02860](https://arxiv.org/abs/1901.02860) | ? | Carries over previous segments |
| [ ] | Long memory | Memorizing Transformers | 2022 | [2203.08913](https://arxiv.org/abs/2203.08913) | ok | Looks up stored keys and values |
| [ ] | Long memory | Infini-attention | 2024 | [2404.07143](https://arxiv.org/abs/2404.07143) | ok | Adds a compressive memory |
| [ ] | Across depth | Attention Residuals | 2026 | [2603.15031](https://arxiv.org/abs/2603.15031) | ok | Attends over earlier layers' outputs |

## 3. CV domain

| Read | Family | Mechanism | Year | ID | Check | Core change | Guide |
|---|---|---|---|---|---|---|---|
| [ ] | Channel | SE-Net | 2017 | [1709.01507](https://arxiv.org/abs/1709.01507) | ok | Squeeze, then reweight channels | [Open](../details/cv/2026-12-23-se-net.md) |
| [ ] | Channel | GSoP | 2018 | [1811.12006](https://arxiv.org/abs/1811.12006) | ok | Second-order channel statistics |  |
| [ ] | Channel | SK-Net | 2019 | [1903.06586](https://arxiv.org/abs/1903.06586) | ? | Selects between kernel sizes |  |
| [ ] | Channel | ECA-Net | 2019 | [1910.03151](https://arxiv.org/abs/1910.03151) | ? | 1D convolution over channels |  |
| [ ] | Channel | FcaNet | 2020 | [2012.11879](https://arxiv.org/abs/2012.11879) | ok | Frequency components, not only the mean |  |
| [ ] | Spatial | Spatial Transformer Network | 2015 | [1506.02025](https://arxiv.org/abs/1506.02025) | ok | Learned geometric transform | [Open](../details/cv/2026-12-23-spatial-transformer.md) |
| [ ] | Spatial | Attention U-Net (medical) | 2018 | [1804.03999](https://arxiv.org/abs/1804.03999) | ? | Gates on skip connections |  |
| [ ] | Channel + spatial | BAM | 2018 | [1807.06514](https://arxiv.org/abs/1807.06514) | ? | Parallel branches |  |
| [ ] | Channel + spatial | CBAM | 2018 | [1807.06521](https://arxiv.org/abs/1807.06521) | ok | Channel, then spatial | [Open](../details/cv/2026-12-23-cbam.md) |
| [ ] | Channel + spatial | DANet | 2018 | [1809.02983](https://arxiv.org/abs/1809.02983) | ? | Self-attention on both axes |  |
| [ ] | Channel + spatial | Triplet Attention | 2020 | [2010.03045](https://arxiv.org/abs/2010.03045) | ok | Rotates the tensor to mix dimensions |  |
| [ ] | Channel + spatial | Coordinate Attention | 2021 | [2103.02907](https://arxiv.org/abs/2103.02907) | ? | Pools height and width separately |  |
| [ ] | Channel + spatial | SimAM | 2021 | ICML 2021, no ID recorded | ? | Parameter-free energy function |  |
| [ ] | Channel + spatial | GAM (Global Attention Mechanism) | 2021 | [2112.05561](https://arxiv.org/abs/2112.05561) | ok | Keeps channel-spatial interaction information | [Open](../details/cv/2026-12-23-gam.md) |
| [ ] | Channel + spatial | EMA | 2023 | [2305.13563](https://arxiv.org/abs/2305.13563) | ok | Multi-scale, cross-spatial learning |  |
| [ ] | Global context | Non-local | 2017 | [1711.07971](https://arxiv.org/abs/1711.07971) | ok | Self-attention over pixels | [Open](../details/cv/2026-12-23-non-local.md) |
| [ ] | Global context | CCNet | 2018 | [1811.11721](https://arxiv.org/abs/1811.11721) | ? | Criss-cross row and column |  |
| [ ] | Global context | GCNet | 2019 | [1904.11492](https://arxiv.org/abs/1904.11492) | ? | Simplified non-local plus SE |  |
| [ ] | Global self-attention | ViT | 2020 | [2010.11929](https://arxiv.org/abs/2010.11929) | ? | All patches attend to all patches |  |
| [ ] | Global self-attention | CaiT | 2021 | [2103.17239](https://arxiv.org/abs/2103.17239) | ? | Separate class-attention layers |  |
| [ ] | Window | Swin | 2021 | [2103.14030](https://arxiv.org/abs/2103.14030) | ? | Shifted windows |  |
| [ ] | Window | Twins | 2021 | [2104.13840](https://arxiv.org/abs/2104.13840) | ? | Local, then subsampled global |  |
| [ ] | Window | Focal | 2021 | [2107.00641](https://arxiv.org/abs/2107.00641) | ? | Fine nearby, coarse far away |  |
| [ ] | Window | CSWin | 2021 | [2107.00652](https://arxiv.org/abs/2107.00652) | ? | Cross-shaped stripes |  |
| [ ] | Window | MaxViT | 2022 | [2204.01697](https://arxiv.org/abs/2204.01697) | ? | Block plus grid attention |  |
| [ ] | Window | Krause Attention | 2026 | [2602.11534](https://arxiv.org/abs/2602.11534) | ok | Distance-based, local top-k normalization |  |
| [ ] | Axial | Axial-DeepLab | 2020 | [2003.07853](https://arxiv.org/abs/2003.07853) | ? | Rows, then columns |  |
| [ ] | Reduced KV | PVT | 2021 | [2102.12122](https://arxiv.org/abs/2102.12122) | ? | Downsamples keys and values |  |
| [ ] | Deformable / routed | Deformable DETR | 2020 | [2010.04159](https://arxiv.org/abs/2010.04159) | ? | Learned sampling points |  |
| [ ] | Deformable / routed | DAT | 2022 | [2201.00520](https://arxiv.org/abs/2201.00520) | ok | Deformable attention backbone |  |
| [ ] | Deformable / routed | BiFormer | 2023 | [2303.08810](https://arxiv.org/abs/2303.08810) | ok | Region routing, then token attention |  |
| [ ] | Channel self-attention | XCiT | 2021 | [2106.09681](https://arxiv.org/abs/2106.09681) | ? | Attends over channel covariance |  |
| [ ] | Channel self-attention | DaViT | 2022 | [2204.03645](https://arxiv.org/abs/2204.03645) | ok | Alternates spatial and channel |  |
| [ ] | Linear | Focused Linear (FLatten) | 2023 | [2308.00442](https://arxiv.org/abs/2308.00442) | ok | Sharpens linear attention |  |
| [ ] | Linear | Agent Attention | 2023 | [2312.08874](https://arxiv.org/abs/2312.08874) | ok | Agent tokens sit between queries and keys |  |
| [ ] | Differential | Visual-Contrast Attention | 2025 | [2511.00833](https://arxiv.org/abs/2511.00833) | ok | Linear differential attention for ViTs |  |
| [ ] | Sparse softmax | Entmax-1.5 ViT | 2026 | [2605.23868](https://arxiv.org/abs/2605.23868) | ok | Swaps softmax for entmax-1.5 |  |
| [ ] | Large kernel | VAN | 2022 | [2202.09741](https://arxiv.org/abs/2202.09741) | ? | Attention maps from convolutions |  |
| [ ] | Object / mask | Slot Attention | 2020 | [2006.15055](https://arxiv.org/abs/2006.15055) | ? | Slots compete for pixels |  |
| [ ] | Object / mask | Mask2Former | 2021 | [2112.01527](https://arxiv.org/abs/2112.01527) | ? | Cross-attention inside predicted masks |  |
| [ ] | Video | TimeSformer | 2021 | [2102.05095](https://arxiv.org/abs/2102.05095) | ? | Splits space and time |  |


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
| `details/` | Dated guide for each mechanism, with diagrams in `images/` |
| `notes/` | Dated reading notes, starting with a [template](../notes/2026-12-23-notes-template.md) |
| `scripts/publish.py` | Checks the newest snapshot and publishes it as the README |

To change the list, edit the newest file in `snapshots/`, then run `python scripts/publish.py`.

## 6. Check log

| Date | Papers added | Report |
|---|---|---|
| 2026-12-23 | 7 to Inbox | [First version, plus five CV guides](../updates/2026-12-23-update.md) |
