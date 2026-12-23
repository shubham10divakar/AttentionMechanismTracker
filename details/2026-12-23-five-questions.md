# The five questions, answered for all 80 mechanisms

[Back to the full list](../README.md) | Written: 2026-12-23

To understand any attention mechanism, ask:

1. What are the queries, keys and values?
2. How is similarity scored?
3. How are the scores normalised?
4. Which tokens can interact?
5. What does it cost?

Most new mechanisms change only one or two of these answers, so the table is also a quick novelty check. The **Core** column says whether [core attention](core/2026-12-23-scaled-dot-product.md) is present: *Yes*, *Changed* (one step is replaced), *Gate* (weights without query-key matching) or *No*.

**Jump to:** [Shared basics](#shared-basics) | [LLM](#llm) | [CV](#cv)

## Shared basics

| Mechanism | Core | 1. Q, K, V | 2. Score | 3. Normalise | 4. Who interacts | 5. Cost |
|---|---|---|---|---|---|---|
| [Scaled dot-product, multi-head](core/2026-12-23-scaled-dot-product.md) | Yes | Three learned projections of the tokens | Dot product divided by √d | Softmax | All pairs, or all past tokens | O(n² d) time and an n × n map |
| [Additive (Bahdanau)](core/2026-12-23-additive-attention.md) | Changed | Q: decoder state; K and V: encoder states | A one-layer tanh network on the pair | Softmax over source words | Each output word sees every source word | O(T_x T_y) network evaluations for source and target lengths |
| [Soft vs hard (Show, Attend and Tell)](core/2026-12-23-soft-hard-attention.md) | Changed | Q: caption state; K and V: image regions | A small network on the pair | Softmax over regions | Soft: all regions; hard: one sampled region | Soft: O(L) per word for L regions; hard: one value read, but noisy training |
| [Global vs local (Luong)](core/2026-12-23-luong-attention.md) | Changed | Q: decoder state; K and V: encoder states | Dot product, bilinear or small network | Softmax, with a Gaussian for the local version | Global: all source words; local: a window of 2D + 1 | Global O(S) per output word; local O(D) |

## LLM

| Mechanism | Core | 1. Q, K, V | 2. Score | 3. Normalise | 4. Who interacts | 5. Cost |
|---|---|---|---|---|---|---|
| [Multi-Query (MQA)](llm/2026-12-23-mqa.md) | Yes | Q: one per head; K and V: one set shared by all heads | Scaled dot product | Softmax | All past tokens | O(n²) scores as before; KV cache smaller by a factor of h |
| [Grouped-Query (GQA)](llm/2026-12-23-gqa.md) | Yes | Q: one per head; K and V: one per group | Scaled dot product | Softmax | All past tokens | O(n²) scores; KV cache smaller by a factor of h / G |
| [Multi-Head Latent (MLA)](llm/2026-12-23-mla.md) | Yes | Q: low-rank projection; K and V: rebuilt from one cached latent | Scaled dot product on content and position parts | Softmax | All past tokens | O(n²) scores; cache of 576 numbers per token and layer in DeepSeek-V2, against 32,768 for full multi-head |
| [Sparse Transformer](llm/2026-12-23-sparse-transformer.md) | Yes | Q, K, V: projections of the same tokens | Scaled dot product | Softmax over the allowed set | A local block plus every l-th earlier token | O(n √n) |
| [Longformer](llm/2026-12-23-longformer.md) | Yes | Q, K, V: same tokens, with separate projections for global tokens | Scaled dot product | Softmax over the allowed set | A window, plus global tokens that see and are seen by all | O(n (w + g)) for g global tokens |
| [BigBird](llm/2026-12-23-bigbird.md) | Yes | Q, K, V: projections of the same tokens | Scaled dot product | Softmax over the allowed set | Window + global tokens + random tokens | O(n (w + g + r)) |
| [Reformer](llm/2026-12-23-reformer.md) | Yes | Q and K: one shared projection; V: its own | Scaled dot product inside a bucket | Softmax inside the bucket | Tokens in the same hash bucket | O(n log n) |
| [Routing Transformer](llm/2026-12-23-routing-transformer.md) | Yes | Q, K, V: projections of the same tokens | Scaled dot product inside a cluster | Softmax inside the cluster | Tokens in the same learned cluster | O(n^1.5 d) |
| [Native Sparse Attention (NSA)](llm/2026-12-23-nsa.md) | Yes | Q: current token; K and V: separate sets for each branch | Scaled dot product | Softmax in each branch, then sigmoid gates | Summaries of all, detail from top blocks, and a recent window | About t/d + 64n + w keys per query instead of t |
| [MoBA](llm/2026-12-23-moba.md) | Yes | Q: current token; K and V: tokens in the chosen blocks | Dot product, first with block averages, then with tokens | Softmax over the chosen tokens | Top-k past blocks plus the current block | O(kB) keys per query, plus one score per block |
| [DeepSeek Sparse Attention (V3.2)](llm/2026-12-23-deepseek-sparse-attention.md) | Yes | Q: current token; K and V: the top-k cached latents | Light ReLU dot product to select, then scaled dot product | Softmax over the selected tokens | The 2,048 best past tokens | Main attention O(nk); the indexer is still O(n²) but much cheaper |
| [Compressed Sparse Attention (DeepSeek-V4)](llm/2026-12-23-compressed-sparse-attention.md) | Yes | Q: current token; K and V: one shared compressed entry | Light indexer to select, then dot product | Softmax over selected entries | Top-k summaries plus 128 recent tokens | About k + 128 entries per query, from a history shortened 4 times |
| [Linformer](llm/2026-12-23-linformer.md) | Yes | Q: tokens; K and V: k learned mixtures of tokens | Scaled dot product | Softmax over the k mixtures | Every token, but only through the mixtures | O(nk) |
| [Linear Transformer](llm/2026-12-23-linear-transformer.md) | Changed | Q, K, V: projections of the same tokens | Dot product of positive feature maps | Divide by the sum of scores | All tokens, or all past tokens | O(n d²) instead of O(n² d) |
| [Performer](llm/2026-12-23-performer.md) | Changed | Q, K, V: projections of the same tokens | Dot product of random positive features | Divide by the sum of scores | All tokens, or all past tokens | O(n m d) |
| [Nystromformer](llm/2026-12-23-nystromformer.md) | Changed | Q, K, V: tokens, plus m averaged landmarks | Scaled dot product with landmarks | Three softmaxes and a pseudo-inverse | All tokens, through the landmarks | O(nm) for fixed m |
| [RWKV](llm/2026-12-23-rwkv.md) | Changed | K and V: tokens; no query, only a gate R | Exponential of the key minus a time decay | Divide by the sum of weights | All past tokens, fading with distance | O(nd) time and O(d) state |
| [RetNet](llm/2026-12-23-retnet.md) | Changed | Q, K, V: projections of the same tokens | Dot product times a distance decay | No softmax; group norm on each head | All past tokens, fading with distance | Parallel O(n²); recurrent O(d²) per token |
| [Gated Linear Attention](llm/2026-12-23-gated-linear-attention.md) | Changed | Q, K, V: projections of the same tokens | Dot product, scaled by the forget gates between the two tokens | None | All past tokens, fading as the data dictates | O(n d²) for a full state; training is split into chunks |
| [DeltaNet](llm/2026-12-23-deltanet.md) | Changed | Q, K, V: projections of the same tokens | Dot product through a memory matrix | None; Q and K are scaled to unit length | All past tokens, unless overwritten | O(n d²) |
| [Kimi Delta Attention (Kimi Linear)](llm/2026-12-23-kimi-delta-attention.md) | Changed | Q, K, V: projections of the same tokens | Dot product through a gated memory | No softmax; RMS norm and a sigmoid output gate | All past tokens, faded or overwritten | O(n d²) for a full state; no cache growth in these layers |
| [Sparsemax](llm/2026-12-23-sparsemax.md) | Changed | Q, K, V: unchanged | Unchanged, for example a scaled dot product | Projection onto the probability simplex | All allowed, but many get exactly zero | O(n²) scores, plus sorting each row |
| [Entmax](llm/2026-12-23-entmax.md) | Changed | Q, K, V: unchanged | Unchanged | Entmax, tunable from dense to sparse | All allowed, but low scores get exactly zero | O(n²) scores, plus finding the threshold |
| [Talking-Heads](llm/2026-12-23-talking-heads.md) | Yes | Q, K, V: one per head, as usual | Scaled dot product, then a mix across heads | Softmax, then another mix across heads | All tokens | O(n²), plus O(h² n²) for the mixing |
| [Differential Transformer](llm/2026-12-23-differential-transformer.md) | Changed | Q and K: two sets per head; V: one set | Scaled dot product, twice | Difference of two softmaxes | All past tokens | O(n²), matched to a standard transformer by halving the heads |
| [Gated Attention](llm/2026-12-23-gated-attention.md) | Yes | Q, K, V: unchanged | Scaled dot product | Softmax, then a sigmoid gate on the output | All past tokens | O(n²); the paper reports under 2% extra latency |
| [QUEST](llm/2026-12-23-quest.md) | Changed | Q, K, V: usual projections, with keys scaled to unit length | Query norm times cosine similarity | Softmax | All tokens | O(n²), the same as standard |
| [Poly-attention](llm/2026-12-23-poly-attention.md) | Changed | Q(1) gives queries; Q(2) to Q(t) act as keys, each with its own values | A polynomial of inner products over a group | Softmax over all groups | Every group of t tokens | Tree form O(n²); Strassen form about O(n^2.37) in theory; general forms cost more |
| [Relative position (Shaw)](llm/2026-12-23-relative-position.md) | Yes | Q: tokens; K and V: tokens plus a distance vector | Scaled dot product, including the distance | Softmax | All allowed tokens | O(n²), plus a small table of distance vectors |
| [RoPE](llm/2026-12-23-rope.md) | Yes | Q and K: rotated by position; V: unchanged | Scaled dot product of rotated vectors | Softmax | All allowed tokens | O(n²), plus a cheap rotation |
| [ALiBi](llm/2026-12-23-alibi.md) | Yes | Q, K, V: projections of the same tokens | Scaled dot product minus a distance penalty | Softmax | All past tokens, with nearer ones favoured | O(n²), with no extra weights |
| [Transformer-XL](llm/2026-12-23-transformer-xl.md) | Yes | Q: current segment; K and V: previous and current segments | Dot product plus three position terms | Softmax | Current past plus the cached segment | O(n (n + m)) for m cached tokens |
| [Memorizing Transformers](llm/2026-12-23-memorizing-transformers.md) | Yes | Q: current token; K and V: local tokens and retrieved memories | Scaled dot product | Softmax for each source, then a learned gate | Local context plus the k nearest memories | Local cost plus a nearest-neighbour search per query |
| [Infini-attention](llm/2026-12-23-infini-attention.md) | Yes | Q: current token; K and V: the segment, plus a memory matrix | Dot product locally, feature-map product for memory | Softmax locally, division by z for memory | The segment exactly, and all older text approximately | O(segment²), plus a fixed-size memory |
| [Attention Residuals](llm/2026-12-23-attention-residuals.md) | Yes | Q: a learned vector per layer; K and V: outputs of earlier layers | Dot product with normalised keys | Softmax over earlier layers | Same token, across all earlier layers | O(L²) per token for L layers; the block version is much cheaper |

## CV

| Mechanism | Core | 1. Q, K, V | 2. Score | 3. Normalise | 4. Who interacts | 5. Cost |
|---|---|---|---|---|---|---|
| [GSoP](cv/2026-12-23-gsop.md) | Gate | No queries or keys: the input scores itself | Channel covariance, then learned layers | Sigmoid per channel | All positions feed one weight per channel | O(N c'²) for the covariance |
| [SK-Net](cv/2026-12-23-sk-net.md) | Gate | No queries or keys: the input scores itself | An MLP on the pooled sum of branches | Softmax across kernel sizes | All positions feed one choice per channel | Two convolution branches plus a small MLP |
| [ECA-Net](cv/2026-12-23-eca-net.md) | Gate | No queries or keys: the input scores itself | 1D convolution over neighbouring channels | Sigmoid per channel | All positions feed one weight per channel | Only k weights: 5 for C = 256, against 8,192 for SE |
| [FcaNet](cv/2026-12-23-fcanet.md) | Gate | No queries or keys: the input scores itself | An MLP on frequency summaries | Sigmoid per channel | All positions feed one weight per channel | Same weights as SE, since the cosines are fixed |
| [Attention U-Net (medical)](cv/2026-12-23-attention-unet.md) | Gate | Decoder signal g acts like a query and skip feature x like a key, but only at the same position | Additive: a small network on x + g | Sigmoid per position | Each position is judged alone, with context from g | A few 1 × 1 convolutions; linear in positions |
| [BAM](cv/2026-12-23-bam.md) | Gate | No queries or keys: the input scores itself | MLP for channels, dilated convolutions for positions | Sigmoid on the sum | A dilated local neighbourhood plus a global channel summary | Small, because it is used only between stages |
| [DANet](cv/2026-12-23-danet.md) | Yes | Position branch: projections of A; channel branch: A itself | Dot product, not scaled | Softmax | All positions in one branch, all channels in the other | O(N² C) for positions plus O(C² N) for channels |
| [Triplet Attention](cv/2026-12-23-triplet-attention.md) | Gate | No queries or keys: the input scores itself | A 7 × 7 convolution in three planes | Sigmoid | A local window in each of three planes | About 3 × 98 = 294 weights, whatever the channel count |
| [Coordinate Attention](cv/2026-12-23-coordinate-attention.md) | Gate | No queries or keys: the input scores itself | 1 × 1 convolutions on row and column averages | Sigmoid | Each position is shaped by its whole row and column | Small: MobileNetV2 grows from 3.5M to 3.95M parameters |
| [SimAM](cv/2026-12-23-simam.md) | Gate | No queries or keys: the input scores itself | Distance from the channel mean | Sigmoid of the inverse energy | Each value is compared with its whole channel | No parameters; linear time |
| [EMA](cv/2026-12-23-ema.md) | Gate | No tokens, but each branch's summary acts like one query over the other's channels | Dot product between a channel summary and a feature map | Softmax on the summaries, sigmoid on the final map | Row, column and 3 × 3 context | Small, thanks to grouping |
| [CCNet](cv/2026-12-23-ccnet.md) | Yes | Q: a pixel; K and V: its row and column | Dot product | Softmax over the cross | Row and column; all pixels after two passes | O(N (H + W)) instead of O(N²) |
| [GCNet](cv/2026-12-23-gcnet.md) | Changed | Q: none, or one learned query shared by all; K and V: all pixels | A learned vector dotted with each pixel | Softmax over pixels | All pixels feed one shared summary | O(N); about 2.52M extra weights on ResNet-50 |
| [ViT](cv/2026-12-23-vit.md) | Yes | Q, K, V: projections of all patches and the class token | Scaled dot product | Softmax | Every patch sees every patch | O(N² D): 197 × 197 scores per head at 224 pixels |
| [CaiT](cv/2026-12-23-cait.md) | Yes | Q: the class token; K and V: class token and all patches | Scaled dot product | Softmax | Class token sees all patches; patches are frozen in these layers | O(N) per class-attention layer |
| [Swin](cv/2026-12-23-swin.md) | Yes | Q, K, V: patches in one window | Scaled dot product plus a position bias | Softmax inside the window | A 7 × 7 window; shifting links neighbours | Linear in image size for fixed M |
| [Twins](cv/2026-12-23-twins.md) | Yes | Local: window patches; global: patches query window summaries | Scaled dot product | Softmax | Own window, then a summary of every window | The two terms above, smallest when the window size balances them |
| [Focal](cv/2026-12-23-focal-transformer.md) | Yes | Q: window patches; K and V: tokens pooled at several scales | Scaled dot product plus a position bias | Softmax over all levels together | Near patches in detail, far patches as summaries | Proportional to the total number of tokens over all levels |
| [CSWin](cv/2026-12-23-cswin.md) | Yes | Q, K, V: patches in one stripe | Scaled dot product | Softmax inside the stripe | A horizontal or vertical stripe per head | The formula above; between window and global |
| [MaxViT](cv/2026-12-23-maxvit.md) | Yes | Q, K, V: patches in one block, then in one grid group | Scaled dot product plus a position bias | Softmax | Local block, then evenly spaced patches everywhere | Linear in image size for fixed P and G |
| [Krause Attention](cv/2026-12-23-krause-attention.md) | Changed | Q, K, V: projections of the tokens | Distance passed through a bell curve, not a dot product | Divide by the sum over the top-k neighbours | The k most similar tokens in a local window | O(N W d) for window size W |
| [Axial-DeepLab](cv/2026-12-23-axial-deeplab.md) | Yes | Q: a pixel; K and V: pixels on its line | Dot product plus learned position terms | Softmax along the line | One column, then one row: together the whole image | O(N m) for line length m |
| [PVT](cv/2026-12-23-pvt.md) | Yes | Q: all patches; K and V: one per R × R block | Scaled dot product | Softmax over the shrunk set | Everything, but at low resolution | O(N² / R²) |
| [Deformable DETR](cv/2026-12-23-deformable-detr.md) | Changed | Q: object or pixel; no keys; V: sampled features | None: weights come straight from the query | Softmax over the K points | K learned points per head | O(K) per query, whatever the image size |
| [DAT](cv/2026-12-23-dat.md) | Yes | Q: all patches; K and V: features at shifted points | Scaled dot product plus a position bias | Softmax over the points | All patches share the same image-dependent points | O(N Ns) for Ns points |
| [BiFormer](cv/2026-12-23-biformer.md) | Yes | Q: patches of a region; K and V: patches of its top-k regions | Dot product, first between regions, then between patches | Softmax over the gathered patches | All patches in the k most related regions | O(N^(4/3)) with the best region size |
| [XCiT](cv/2026-12-23-xcit.md) | Changed | Q, K, V: usual projections, but each channel acts as a token | Cosine similarity between channels, divided by a temperature | Softmax over channels | All channels; patches do not interact in this step | O(N d² / h): linear in the number of patches |
| [DaViT](cv/2026-12-23-davit.md) | Yes | Patches of a window, then channels of a group | Scaled dot product | Softmax | A local window, then all channels in a group | Linear in the number of patches |
| [Focused Linear (FLatten)](cv/2026-12-23-focused-linear-attention.md) | Changed | Q, K, V: projections of all patches | Dot product of focused feature maps | Not written in the paper's formula; code usually divides by the sum | All patches, plus a local convolution | O(N d²) |
| [Agent Attention](cv/2026-12-23-agent-attention.md) | Yes | Gather: agents query patches; hand out: patches query agents | Scaled dot product | Softmax, twice | All patches, through n agents | O(N n d): linear in N |
| [Visual-Contrast Attention](cv/2026-12-23-visual-contrast-attention.md) | Changed | Middle tokens query patches, then patches query middle tokens | Scaled dot product, four times | Differences of softmaxes | All patches, through the middle tokens | O(N n d): linear in N |
| [Entmax-1.5 ViT](cv/2026-12-23-entmax-vit.md) | Changed | Q, K, V: projections of all patches | Scaled dot product | Entmax-1.5: weak links get exactly zero | All patches are reachable, but few are used | O(N²), plus finding the threshold |
| [VAN](cv/2026-12-23-van.md) | Gate | No queries or keys: the input scores itself | Large-kernel convolution | None, not even a sigmoid | A window of about 21 × 21 | Linear in image size |
| [Slot Attention](cv/2026-12-23-slot-attention.md) | Changed | Q: slots; K and V: image features | Scaled dot product | Softmax over slots (the queries), then a weighted mean over pixels | Every slot sees every pixel | O(T N S) for T rounds |
| [Mask2Former](cv/2026-12-23-mask2former.md) | Yes | Q: object queries; K and V: image features | Dot product plus a mask | Softmax over the masked pixels | Only pixels inside the predicted object | O(number of queries × N) per layer |
| [TimeSformer](cv/2026-12-23-timesformer.md) | Yes | Q, K, V: patches, with new projections in each step | Scaled dot product | Softmax over time, then over space | Same place in all frames, then all places in one frame | N + F + 2 comparisons per patch instead of NF + 1 |
| [SE-Net](cv/2026-12-23-se-net.md) | Gate | No queries or keys: the input scores itself | A two-layer MLP on the channel averages | Sigmoid per channel | All positions feed one weight per channel | 2C²/r weights: 8,192 for C = 256 |
| [CBAM](cv/2026-12-23-cbam.md) | Gate | No queries or keys: the input scores itself | MLP for channels, then a 7 × 7 convolution for positions | Sigmoid, twice | All positions for the channel step, a 7 × 7 window for the spatial step | 2C²/r + 98 weights: 8,290 for C = 256 |
| [Spatial Transformer Network](cv/2026-12-23-spatial-transformer.md) | No | None: a small network predicts a transform | None: positions are computed, not compared | None: bilinear weights already sum to 1 | Each output reads four input pixels | The localisation network, plus about four reads per output value |
| [GAM (Global Attention Mechanism)](cv/2026-12-23-gam.md) | Gate | No queries or keys: the input scores itself | MLP at each position, then two 7 × 7 convolutions | Sigmoid, twice | A local neighbourhood only, despite the name | 2C²(1 + k²)/r weights: 409,600 for C = 256 |
| [Non-local](cv/2026-12-23-non-local.md) | Yes | Q, K, V: 1 × 1 convolutions of all positions | Dot product (three other choices were tested) | Softmax in the default version | Every position sees every position | O(N²) scores plus 2C² weights |
