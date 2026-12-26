# LLM8 - Vision Prefix Design (VIS)

> **Status**: Target state. This document defines the minimal vision path for
> the llm8 trainer: an image prefix on the existing token sequence, a
> patch projection parameter, and an ignore-masked caption loss.
>
> **Audience**: Maintainers of `llm8-trainer`, `llm8-cuda`, `llm8-corpus`.
> Stories live in the group `BACKLOG.md`; code comments reference
> `design/llm8-vision-design.md` §numbers.

## 1. Scope & Context

The trainer is a text-token transformer: a byte-level BPE tokenizer, one tied
embedding/output table (`wte`), causal attention, next-token cross-entropy,
and a hand-written CPU model plus a device mirror that runs the same math
through the kernels in `llm8-cuda`. The corpus path reads UTF-8 text
(`fs::read_to_string`) and splits it into lines.

Vision needs two things the text path does not have:

1. A way for the model to consume image data that is not a token id.
2. A loss that skips rows which are not text (image positions and padding).

Everything else - the transformer blocks, RoPE, SwiGLU, the tied head, the
optimizer, the kernels - already operates on arbitrary `[rows, dim]` vectors
and stays unchanged.

### 1.1 What exists today

| Capability | Where | State |
|---|---|---|
| Byte BPE tokenizer (train/encode/decode/save/load) | `llm8-trainer/src/tokenizer.rs` | Implemented |
| CPU transformer, forward + backward, tied head | `llm8-trainer/src/model.rs` | Implemented |
| Device mirror, chained kernels, AdamW | `llm8-trainer/src/device_model.rs` | Implemented |
| Causal attention, matmul, rmsnorm, rope, swiglu, adamw, CE kernels | `llm8-cuda/src/kernels.rs` | Implemented |
| Text corpus extractors (Rust code, smoke, rustc errors) | `llm8-corpus/extractors/` | Implemented |
| Prefix embeddings, patch projection, ignore-masked CE | this design | Target |

## 2. Goals and Non-Goals

### 2.1 Goals

1. Feed image data into the existing transformer with one new parameter
   group (`w_img`), no new transformer block and no CNN encoder.
2. Keep the text path bit-identical: `Config` is unchanged, existing kernel
   entry points keep their signatures, existing tests keep their inputs.
3. Prove correctness the same way the text path is proven: CPU finite
   difference, GPU parity gate, tiny overfit demo.
4. Stay dataset-agnostic: the only modality-specific input is the dataset
   file; the trainer learns on any image and caption pairs.

### 2.2 Non-goals

- **Audio.** The prefix mechanism applies to frame vectors, but audio output
  needs a codec or a continuous head. That is a separate design.
- **Audio.** Covered by the audio design (`design/llm8-audio-design.md`),
  not this document.
- **Multi-image, VQA, detection, discrete image tokens, CNN/ViT encoders.**

## 3. Architecture

```mermaid
flowchart LR
    IMG["image H x W x C"] --> PAT["patchify<br/>P x P patches"]
    PAT --> PROJ["w_img<br/>patch_dim -> dim"]
    PROJ --> PREFIX["prefix embeddings<br/>positions 0..n_img-1"]
    TXT["caption text<br/>BPE ids"] --> WTE["wte lookup<br/>positions n_img..T-1"]
    PREFIX --> SEQ["[prefix rows + text rows]"]
    WTE --> SEQ
    SEQ --> TR["transformer blocks<br/>causal, RoPE"]
    TR --> HEAD["tied head wte^T"]
    HEAD --> CE["CE with ignore mask<br/>image rows and padding skipped"]
```

### 3.1 Components

| Component | File | Role |
|---|---|---|
| `VisionSpec` | `llm8-trainer/src/vision.rs` (new) | Image geometry and patch size |
| `patchify` | `llm8-trainer/src/vision.rs` | Image buffer to `[n_img, patch_dim]` rows |
| `VisionHead` | `llm8-trainer/src/model.rs` | `w_img` matrix and its gradient |
| `EmbedRoute` | `llm8-trainer/src/model.rs` | Row routing for embedding gradients |
| `ImageBatch` | `llm8-trainer/src/vision.rs` | Patches plus caption ids/targets for a batch |
| `vision.dat` reader | `llm8-trainer/src/vision.rs` | Length-delimited records |
| `DeviceVision` | `llm8-trainer/src/device_model.rs` | Resident `w_img` plus moments |
| Mixed gather / scatter, ignore CE | `llm8-cuda/src/kernels.rs` | Device parity for §5.4 and §5.5 |
| `image_corpus.py` | `llm8-corpus/extractors/` | Synthetic demo and PGM/PPM harvest |

### 3.2 Design decisions

- **`Config` is not extended.** Every test constructs `Config { .. }` with a
  struct literal; a new field would churn every fixture for a capability most
  models do not use. The vision state rides on the model as
  `Model::vision: Option<VisionHead>`, enabled by `Model::new_with_vision`.
- **RoPE provides image positions.** Prefix rows occupy positions
  `0..n_img-1`, so the existing rotation gives patches a relative order. No
  learned position parameter is added.
- **The causal mask is unchanged.** Every caption position follows every
  image position, so caption tokens attend to all patches. Image patch `i`
  attends to patches `0..i`, which is sufficient for a prefix encoder.
- **The loss mask is an out-of-range sentinel.** `IGNORE_TARGET` on the CPU
  and `-1` on the device mark image and padding rows. No vocabulary row is
  spent on it.
- **Embedding gradients are routed by row.** Text rows scatter `dx` into
  `g_wte`; image rows accumulate into `g_w_img`. The output path through the
  tied head is unchanged.
- **Device additions are new entry points.** `gather_mixed`, `scatter_mixed`,
  `ce_loss_sum_ign`, `ce_dlogits_ign` are added beside the existing kernels;
  the text path keeps calling the existing ones.

## 4. Data and Formats

### 4.1 Image geometry

`VisionSpec` carries `img_h`, `img_w`, `img_c`, `patch`. Constraints:

- `img_h % patch == 0` and `img_w % patch == 0`.
- `n_img = (img_h / patch) * (img_w / patch)`.
- `patch_dim = patch * patch * img_c`.
- `patch_dim` and `n_img` are derived, never stored.

### 4.2 Sample layout

A sample is one sequence of exactly `max_seq` rows:

| Row range | Content | Input embedding | Loss |
|---|---|---|---|
| `0 .. n_img` | image patches | `w_img` projection | ignored |
| `n_img` | `BOS` separator (id 0) | `wte` lookup | target `caption[0]` |
| `n_img + 1 .. n_img + 1 + L` | caption token ids | `wte` lookup | next-text-token CE; last token targets `PAD` |
| after caption | padding | `PAD` lookup | ignored |

`T = max_seq` and `T >= n_img + 3` so a BOS row and at least one caption token
exist. The BOS row is required: without it the first counted target is
`caption[0]`, predicted from the last image row, which trains the prefix to
guess the first token instead of encoding the image. Every row of
`[n_img .. n_img + 1 + L)` is counted, so the loss mean covers the whole
caption; the last caption row targets `PAD`, which teaches the model to stop
and ends generation on the first `PAD`. Padding rows are ignored.

### 4.3 Special ids

In vision mode the BPE vocabulary keeps ids `0..vocab_size` (bytes and
merges) and two ids are appended:

| Id | Name | Meaning |
|---|---|---|
| `vocab_size` | `IMG` | Placeholder id written in image rows (never looked up) |
| `vocab_size + 1` | `PAD` | Padding id for short captions |

The model vocabulary is `vocab_size + 2`. Text-only models keep the current
`vocab_size + 1` and the byte-0 BOS separator.

### 4.4 Dataset file (`vision.dat`)

Length-delimited little-endian records, so binary pixels never pass through a
UTF-8 text path:

```
magic      8 bytes  "LLM8VIS1"
n_records  u32
per record:
  img_h u32, img_w u32, img_c u32, patch u32
  caption_len u32
  caption bytes (UTF-8, caption_len bytes)
  pixels f32 x (img_h * img_w * img_c), row-major, normalized to [-1, 1]
```

All records in one file share the same geometry; a mismatching record is a
load error. The reader validates lengths before reading pixels.

### 4.5 Checkpoint (`config.txt`, `weights.bin`)

`config.txt` gains optional numeric keys written by vision runs (the reader
parses integers, so every key stays numeric):

```
vision=1 img_h=8 img_w=8 img_c=1 patch=4
```

`weights.bin` keeps its header at four `u32` fields:

```
vocab u32, dim u32, layers u32, w_img_present u32
```

followed by the existing blocks (`wte`, per-layer parameters, `final_norm`)
and, when `w_img_present == 1`, one trailing `w_img` f32 block
(`patch_dim * dim` values). `load_model` reads the flag, allocates
`VisionHead` from `config.txt`, and reads the block. Checkpoints are local
artifacts; the format changes in place, no migration path.

## 5. Forward and Backward

### 5.1 Patchify

For patch row `py` and column `px`, the patch vector is the flattened
subimage in `(dy, dx, ch)` order:

```
v[((dy * patch + dx) * img_c) + ch] = img[((py*patch + dy) * img_w + (px*patch + dx)) * img_c + ch]
```

Patch order is `py` ascending then `px` ascending, so position increases
left-to-right, top-to-bottom.

### 5.2 Mixed embedding

`w_img` has shape `[patch_dim, dim]`. Per sequence, `n_img` patch rows are
projected and placed at the prefix positions:

```
x_emb[seq*T + p]      = patches[seq*n_img + p] @ w_img      for p < n_img
x_emb[seq*T + p]      = wte[ids[seq*T + p]]                  for p >= n_img
```

The existing dense stack (RMSNorm, RoPE, causal attention, SwiGLU) consumes
`x_emb` unchanged.

### 5.3 Mask, positions, padding

- **Prefix mask (V-5).** Rows with `pos < n_img` attend to every row with
  `pos < n_img` (the image block is bidirectional); all later rows keep the
  causal mask. `n_img == 0` is the plain causal attention, so the text path
  is unchanged. CPU forward/backward and `attn_forward_prefix` /
  `attn_backward_prefix` implement the same limit `lim = i < n_img ? n_img -
  1 : i`.
- Position for RoPE is the row index within the sequence, which is the
  existing `pos = row % T` behavior.
- Padding rows are placed after the caption. Their targets are ignored, so
  their loss gradient is zero and they cannot influence earlier rows
  (causality plus the prefix boundary).

### 5.4 Loss with ignore

Cross-entropy covers only rows whose target is not `IGNORE_TARGET`:

```
count  = rows with target != IGNORE_TARGET        (must be >= 1)
inv_n  = 1 / count
loss   = sum over counted rows of (logsumexp(logits) - logits[target]) * inv_n
```

Ignored rows produce zero `d_logits`. The batch builder rejects a batch with
`count == 0`.

### 5.5 Gradients

| Path | Rows | Computation |
|---|---|---|
| `g_wte` input | text rows only | `g_wte[ids[row]] += dx[row]` |
| `g_w_img` | image rows only | `dW_img += patches^T @ dx_img` |
| `g_wte` output (tied head) | counted rows only | `g_wte[v] += d_logits[row, v] * h_normed[row]` |

`dx_img` is the `[batch * n_img, dim]` slice of the bottom gradient whose
rows satisfy `row % T < n_img`. Ignored rows have zero `d_logits`, so their
`dx` is zero; the text-row scatter for a padding row therefore adds zero.
Patch pixels are input data, so `d_patches` is not needed.

### 5.6 Dense core refactor

`Model::forward_backward` is split into a dense core and the row source:

- `forward_backward_dense(&mut self, x_emb: &Mat, targets: &[usize], ignore:
  usize, route: EmbedRoute) -> f32` holds the existing forward and backward
  math, now with the ignore mask and the routed embedding gradient.
- `forward_backward(ids, targets)` builds `x_emb` from `wte` and calls the
  core with `ignore = IGNORE_TARGET` and `EmbedRoute::Text`.
- `forward_backward_vision(ids, targets, patches: &Mat, n_img)` builds mixed
  `x_emb` and calls the core with `EmbedRoute::Mixed { n_img, patches }`.

`Mat` gains `transpose()` for the `patches^T @ dx_img` product and `Grad`
gains an accumulate helper for it. `Model::new` keeps `vision: None`;
`Model::new_with_vision(cfg, spec)` initializes `w_img` with the layer init
scale. `zero_grads` also clears `g_w_img`.

Inference mirrors training: `Model::logits_last` is split into a dense core
that takes row embeddings, plus `logits_last` (ids only) and
`logits_last_prefix(prefix: &Mat, ids: &[usize])` (prefix rows then text
rows).

## 6. Device Parity

The device model mirrors the CPU path exactly, as it does for text
(`tests/gpu_step.rs` is the existing proof).

### 6.1 New kernels (`llm8-cuda/src/kernels.rs`, `SUPPORT_SRC`)

| Kernel | Purpose |
|---|---|
| `gather_mixed_rows` | `x[row] = prefix` for `row % T < n_img`, else `wte[ids[row]]`; `n_img == 0` is the plain gather |
| `scatter_add_mixed_rows` | `g_wte[ids[row]] += dx[row]` for `row % T >= n_img` only |
| `ce_loss_sum_ign` | `ce_loss_sum` that skips `target == -1` rows |
| `ce_dlogits_ign` | `ce_dlogits` that leaves `target == -1` rows zero |
| `collect_prefix_rows` | gather `dx` rows with `row % T < n_img` into a contiguous `[batch*n_img, dim]` buffer |

Wrappers on `Support`: `gather_mixed`, `scatter_mixed`, `ce_loss_sum_ign`,
`ce_dlogits_ign`, `collect_prefix_rows`. The existing kernels and wrappers are
untouched, so the text step is unchanged.

### 6.2 Device model

- `DeviceVision { w_img, g_w_img, m_w_img, v_w_img }` on `DeviceModel.vision`.
- `DeviceModel::from_cpu` copies `cpu.vision`; `to_cpu` copies back.
- `forward_backward_vision(ids, targets, patches: &ImageBatch)`:
  1. `prefix = mm.forward(patches, w_img, batch*n_img, patch_dim, d)`.
  2. `x = sup.gather_mixed(wte, ids, prefix, batch, T, n_img, d)`.
  3. Dense stack, unchanged.
  4. `count` from host targets; `ce_loss_sum_ign` then `loss / count`.
  5. `ce_dlogits_ign` with `inv_n = 1/count`.
  6. Backward stack, unchanged.
  7. `dx_img = sup.collect_prefix_rows(dx, batch, T, n_img, d)`;
     `g_w_img = mm.forward(patches, dx_img, patch_dim, batch*n_img, d, true,
     false)`.
  8. `g_wte` input scatter via `sup.scatter_mixed`.
- `adamw_update` also steps `w_img` with its own moments.
- `forward_backward`, `eval_loss`, `train_step` keep their signatures and
  delegate to the shared core with no vision state.

### 6.3 Tags

The new kernels are additive and tag `v1.0.0` carries the complete kernel
set: prefix support, prefix attention and device patchify. `llm8-trainer`
pins `v1.0.0`.

### 6.4 Device patchify (V-6)

`patchify_rows` in `SUPPORT_SRC` splits a `[batch, img_h * img_w * img_c]`
device pixel buffer into `[batch * n_img, patch_dim]` rows in the same
`(dy, dx, ch)` order as the host `patchify`. `Support::patchify` wraps it;
`DeviceModel::forward_backward_vision_pixels` /
`train_step_vision_pixels` / `eval_loss_vision_pixels` take raw pixels and
run the kernel before the projection. `tests/prefix_and_patchify.rs` checks
both kernels against CPU references, and `tests/gpu_vision_step.rs` adds a
pixel-path gate that matches the host-patchify step at identical weights.

## 7. Training and Inference

### 7.1 Training CLI

```
trainer --vision data/vision.dat --out models/vision \
        --steps 2000 --batch 2 --vocab 128 --dim 64 --heads 2 --layers 2 \
        --seq 24 [--gpu]
```

- `--vision` selects the dataset reader; `--data` stays the text path.
- The BPE tokenizer trains on the caption strings of the dataset.
- Records are shuffled once and cycled; the tail of the record list is the
  held-out validation split, validated with `forward_backward_vision`.
- Shape flags keep their meaning. `max_seq` must fit `n_img` plus the longest
  caption plus one padding row; the loader reports the requirement on error.
- `--gpu` uses `forward_backward_vision`; no CPU fallback is added.

### 7.2 Inference CLI

```
trainer caption --model models/vision --image path/to/image.pgm [--tokens 32]
```

- Reads the geometry from `config.txt`, patchifies on the host, computes the
  prefix with `w_img`, and samples from `logits_last_prefix` until `PAD` or
  the token limit.
- Sampling starts from the `BOS` row after the prefix, exactly as training
  packs the caption, and stops on `PAD`.
- `--image` accepts PGM (P5) and PPM (P6) with maxval 255; `--from-data
  data/vision.dat --record N` replays a dataset record instead.
- `--expect "<caption>"` prints `match: PASS` or `match: FAIL` so the result
  can be recorded as evidence through `llm8-kb`.

### 7.3 Group targets

| Target | Action |
|---|---|
| `make vision-corpus` | `image_corpus.py --out llm8-trainer/data/vision.dat` |
| `make vision-tiny` | Train the tiny demo on `models/vision` |
| `make vision-gpu` | Same run with `--gpu` |
| `make caption IMAGE=...` | Caption one image with `models/vision` |

### 7.4 Dataset extractor (`llm8-corpus/extractors/image_corpus.py`)

- `--out` (default `data/vision.dat`), `--h --w --c --patch` (default 8 8 1 4).
- With no `--images`, writes the deterministic synthetic demo: six shapes
  (square, cross, bar horizontal, bar vertical, diagonal, ring) at two
  brightness levels on 8x8 grayscale, with captions of the form
  `shape=square brightness=high`. The tiny model memorizes them and proves
  the loop end to end, like the bundled Rust demo does for text.
- With `--images <dir>`, reads each `.pgm`/`.ppm` file paired with a `.txt`
  caption of the same stem, normalizes to [-1, 1], and validates geometry.

## 8. Verification Gates

| Gate | Repo | Proves |
|---|---|---|
| `tests/vision_gradcheck.rs` | `llm8-trainer` | Finite-difference agreement for `w_img` entries, the ignore mask, the row routing, and the prefix mask |
| `tests/vision_overfit.rs` | `llm8-trainer` | A tiny model reduces loss on two image/caption pairs and reproduces both captions greedily |
| `tests/gpu_vision_step.rs` | `llm8-trainer` | Device step with a prefix matches the CPU model: loss, `g_w_img`, `g_wte`, layer grads; skips without a CUDA device |
| `tests/support_ignore.rs` | `llm8-cuda` | `ce_loss_sum_ign` and `ce_dlogits_ign` match a CPU reference; `gather_mixed` and `collect_prefix_rows` match index math; skip without a CUDA device |
| `tests/prefix_and_patchify.rs` | `llm8-cuda` | Prefix-LM attention forward/backward match CPU; device patchify matches the host oracle |
| `tests/gradcheck.rs`, `tests/gpu_step.rs` | `llm8-trainer` | Unchanged: the text path is bit-identical |
| `make check` | `llm8-corpus` | Extractor syntax; the synthetic writer round-trips through the reader |

## 9. Delivery Map

| ID | Story | Repo | Estimate |
|---|---|---|---|
| VIS-1 | `VisionSpec`, `patchify`, `VisionHead`, dense core, ignore mask, `w_img` gradient, gradcheck | `llm8-trainer` | M |
| VIS-2 | Mixed gather/scatter, prefix collect, ignore CE kernels, `DeviceVision`, tag `v1.0.0`, GPU gates | `llm8-cuda`, `llm8-trainer` | M |
| VIS-3 | `vision.dat` reader/writer, synthetic demo, PGM/PPM harvest | `llm8-corpus`, `llm8-trainer` | S |
| VIS-4 | `--vision` training, checkpoint format, `caption` subcommand, Make targets, overfit gate | `llm8-trainer`, `llm8` | M |
| VIS-5 | Prefix (bidirectional) mask for the image block - **done** | `llm8-trainer`, `llm8-cuda` | S |
| VIS-6 | Device-side patchify kernel - **done** | `llm8-cuda` | S |
| VIS-7 | Audio prefix design: frame front end, output head options - **done** (`design/llm8-audio-design.md`) | group design | S |

## 10. Risks and Open Points

- **Vocabulary from captions only.** A vision run trains its own BPE on the
  captions, so its text vocabulary is unrelated to a text model's. A shared
  tokenizer would be a separate option, not part of the minimal path.
- **Position shift.** Captions start at position `n_img`, so a vision model
  does not share text-only positional statistics. This is expected; it is
  why image-aware inference always goes through `logits_last_prefix`.
- **Image block mask.** The prefix mask (V-5) makes the image block
  bidirectional; the mask is per sequence row and costs the same as causal.
- **Device patchify.** `patchify_rows` runs on device (V-6); the host still
  holds the pixel copy for the `ImageBatch`, which is one upload per batch.
- **`w_img` init.** Uses the same scale as the layer weights. The gradcheck
  and overfit gates catch a bad scale before any training run does.
