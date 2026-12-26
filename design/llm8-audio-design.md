# LLM8 - Audio Prefix Design (AUD)

> **Status**: Design only. This document defines the audio path for the llm8
> trainer: a frame front end that produces prefix rows, and the output-head
> options for generation. Implementation stories live in the group
> `BACKLOG.md` as `AUD-*`.
>
> **Audience**: Maintainers of `llm8-trainer`, `llm8-cuda`, `llm8-corpus`.
> Code comments reference `design/llm8-audio-design.md` §numbers.

## 1. Scope & Context

The vision path (`design/llm8-vision-design.md`) established a reusable shape:
a modality-specific front end produces `[n_mod, feature_dim]` rows, one new
projection `w_mod` maps them to `dim`, and the rows become a prefix of the
token sequence. The transformer, RoPE positions, prefix mask, ignore-masked
loss, and the device kernels do not change.

Audio is harder than images in one place: an image is one fixed-size prefix,
but audio has two directions.

- **Audio understanding** (classification, speech-to-text, audio captioning)
  is a prefix task exactly like vision: frames become prefix rows, text is
  generated as the caption. This is the part the existing machinery supports.
- **Audio generation** (text-to-speech, music) predicts continuous signals or
  a compressed token stream, not text tokens. That needs a new output head.

This design covers both, with the prefix path as the first milestone and the
generation head as a separate story.

## 2. Goals and Non-Goals

### 2.1 Goals

1. Add an audio front end with one projection parameter (`w_aud`), mirroring
   `w_img` (VIS §5.2).
2. Reuse the prefix mask (VIS V-5), the ignore-masked CE (VIS §5.4), and
   every transformer kernel unchanged.
3. Support audio understanding end to end on CPU and device, proven with the
   same gates the vision path uses.
4. Define the generation head clearly enough to implement later without
   redesigning the prefix path.

### 2.2 Non-goals

- **Speech recognition quality.** The bundled demo is synthetic tones and
  words, not a speech corpus; accuracy on real speech needs a real dataset
  and a larger model, not different code.
- **Streaming.** The prefix is a full clip processed as one batch item, the
  same way an image is one fixed prefix. Real-time chunking is a separate
  design.
- **Audio decode.** No WAV/MP3/FLAC decoder in the core; a mono PCM f32
  `.wav` reader (RIFF header + PCM payload) is enough for the demo, and
  resampling is a corpus-script concern.
- **A neural codec.** Discrete audio tokens come from an external codec that
  emits integer ids; a codec implementation is not part of this group.

## 3. Architecture

```mermaid
flowchart LR
    WAV["mono PCM f32 clip<br/>16 kHz"] --> FRAME["frame front end<br/>STFT magnitude or log-mel"]
    FRAME --> PATCH["stack frames<br/>P x F patch"]
    PATCH --> PROJ["w_aud<br/>feature_dim -> dim"]
    PROJ --> PREFIX["audio prefix rows<br/>positions 0..n_aud-1"]
    TXT["caption text<br/>BPE ids"] --> WTE["wte lookup"]
    PREFIX --> SEQ["[audio rows + BOS + text]"]
    WTE --> SEQ
    SEQ --> TR["transformer blocks<br/>prefix mask, RoPE"]
    TR --> HEAD["tied head wte^T"]
    HEAD --> CE["CE with ignore mask"]
```

### 3.1 Components

| Component | File | Role |
|---|---|---|
| `AudioSpec` | `llm8-trainer/src/audio.rs` (new) | Sample rate, frame window/hop, frame/patch counts |
| `frames_from_pcm` | `llm8-trainer/src/audio.rs` | PCM samples to `[n_frames, bins]` features |
| `AudioBatch` | `llm8-trainer/src/audio.rs` | Padded features plus caption ids/targets |
| `audio.dat` reader | `llm8-trainer/src/audio.rs` | Length-delimited records (AUD §4.4) |
| `AudioHead` | `llm8-trainer/src/model.rs` | `w_aud` matrix and its gradient |
| `audio_corpus.py` | `llm8-corpus/extractors/` | Synthetic tone demo plus WAV harvest |
| `DeviceAudio` | `llm8-trainer/src/device_model.rs` | Resident `w_aud` plus moments |
| device frame/prefix kernels | `llm8-cuda/src/kernels.rs` | Parity for AUD §5.4 |

### 3.2 Design decisions

- **The prefix mechanism is shared, not duplicated.** `EmbedRoute::Mixed`
  already routes `row % t < n_mod` rows to a projection gradient. Audio
  generalizes the mode name from `IMG` to `MOD`; `VisionHead` and
  `AudioHead` share one `ModalityHead` struct so the dense core learns one
  routing rule, not two.
- **The front end runs on the host first.** STFT magnitude or log-mel is a
  few lines of loop code; a GPU kernel for it is a later optimization
  (AUD-4), the same sequencing as patchify (VIS V-6).
- **Feature patches, not raw samples.** Frames are stacked into `P x F`
  patches exactly like image pixels into `P x P`; `n_aud` is small and each
  row is a short spectrogram tile, which keeps the prefix within `max_seq`.
- **Text captions keep the BOS separator and PAD stop target** (VIS §4.2):
  audio rows are ignored, the BOS row targets the first caption token, the
  last caption token targets PAD.
- **Output generation is a separate head, not a change to the prefix.** The
  understanding path never needs it; the generation path adds a head with
  its own loss.

## 4. Data and Formats

### 4.1 Audio geometry

`AudioSpec` carries `sample_rate`, `win` (window samples), `hop` (hop
samples), `bins` (STFT bins or mel bands), `patch_frames` (frames per
prefix row). Constraints:

- `frame_samples = win`, `frame_count = 1 + (samples - win) / hop` for a
  clip of at least `win` samples.
- `n_aud = ceil(frame_count / patch_frames)`.
- `feature_dim = patch_frames * bins`.
- A clip shorter than `win` is zero-padded to one frame; a clip longer than
  the configured maximum is truncated and recorded.

### 4.2 Sample layout

Same as vision (VIS §4.2), with audio rows replacing image rows:

| Row range | Content | Input embedding | Loss |
|---|---|---|---|
| `0 .. n_aud` | audio feature patches | `w_aud` projection | ignored |
| `n_aud` | `BOS` separator (id 0) | `wte` lookup | target `caption[0]` |
| `n_aud + 1 ..` | caption token ids | `wte` lookup | next-token CE; last targets `PAD` |
| after caption | padding | `PAD` lookup | ignored |

### 4.3 Special ids and checkpoint

The vision special ids apply unchanged: `IMG` (id `vocab_size`) is the
placeholder written in modality rows, `PAD` (`vocab_size + 1`) is padding.
The checkpoint `config.txt` gains an `audio=1 sample_rate=... win=... hop=...
bins=... patch_frames=...` key set beside the vision keys, and `weights.bin`
keeps its four-`u32` header with the fourth flag marking a trailing modality
block (the same position `w_img` occupies; a model carries vision or audio,
not both, in this design).

### 4.4 Dataset file (`audio.dat`)

Length-delimited little-endian records, mirroring `vision.dat`:

```
magic      8 bytes  "LLM8AUD1"
n_records  u32
per record:
  sample_rate u32, win u32, hop u32, bins u32, patch_frames u32
  sample_count u32
  caption_len u32
  caption bytes (UTF-8)
  samples f32 x sample_count, mono PCM normalized to [-1, 1]
```

All records share one geometry; a mismatching record is a load error.

## 5. Front End and Model

### 5.1 Frame extraction

Host-side, per clip:

1. **Window**: Hann window of `win` samples.
2. **Transform**: a real DFT magnitude over `win` samples, or a triangular
   mel filterbank over the magnitudes when `bins` differs from `win / 2`.
3. **Log scale**: `log(magnitude + 1e-6)`, then per-clip standardization
   (zero mean, unit variance) so recordings of different loudness compare.

The exact transform is a parameter of `AudioSpec`: `"stft"` for raw
magnitudes, `"mel"` for mel bands. The first implementation ships `"stft"`.

### 5.2 Patch stacking

Consecutive `patch_frames` frames are flattened into one row in
`(frame, bin)` order; a partial tail patch is zero-padded. Patch order is
time ascending, so RoPE position increases with time exactly as it does with
image patch order.

### 5.3 Model change

`w_aud` has shape `[feature_dim, dim]`, initialized at the layer scale and
stepped by AdamW with its own moments, identical to `w_img` (VIS §5.2,
§6.2). The dense core, the prefix mask, and the tied head are unchanged.
`Model::new_with_audio(cfg, spec)` mirrors `Model::new_with_vision`.

### 5.4 Device parity

The device path mirrors vision:
`gather_mixed` / `scatter_mixed` / `collect_prefix` take `n_mod` in place of
`n_img` and work for any modality prefix; `ce_loss_sum_ign` and
`ce_dlogits_ign` are shared. A device frame-front-end kernel (window, DFT or
mel, log) is an optional later story (AUD-4); until then the host produces
features and the device receives `[batch * n_aud, feature_dim]` rows.

## 6. Output Generation Head

Audio generation needs a model that predicts audio, not only a prefix.

### 6.1 Option A: discrete audio tokens (recommended first)

An external codec encodes clips into sequences of integer token ids over a
codec vocabulary. Those ids join the model vocabulary as a second token
range; the existing tied head and cross-entropy loss then apply with no new
backward path. The model is a sequence model over `[text tokens | audio
tokens]`, and the prefix mask gives bidirectional text-to-audio conditioning
where wanted.

- **Cost**: a codec vocabulary (a few thousand ids) grows the tied table,
  and the codec is an external dependency.
- **Gain**: zero new kernels, zero new loss; the whole training and
  inference path already exists.

### 6.2 Option B: continuous head

A linear head maps `dim` to `frame_samples` (or to a mel frame) and the loss
is MSE or a spectral loss. This needs:

- a new CPU backward for the head,
- a new CUDA kernel for the head gradient,
- a continuous-decoding path in the caption equivalent (`synthesize`).

- **Cost**: a real new loss and kernel, plus an audio-quality gate.
- **Gain**: no codec, and output resolution is unbounded by a vocabulary.

### 6.3 Recommendation

Ship Option A when a codec is acceptable; ship Option B only when a gate
shows discrete tokens cannot represent the target audio at the model size.
The prefix path is independent of both and lands first.

## 7. Training and Inference

### 7.1 Training CLI

```
trainer --audio data/audio.dat --out models/audio \
        --steps 2000 --batch 4 --vocab 256 --dim 64 --heads 4 --layers 2 \
        --seq 48 [--gpu]
```

- `--audio` selects the audio dataset reader; `--data` stays text and
  `--vision` stays vision.
- The tokenizer trains on the captions, exactly as in vision.
- Held-out validation uses the same tail split and ignore-masked CE.

### 7.2 Inference CLI

```
trainer listen --model models/audio --audio path/to/clip.wav [--tokens 24]
trainer listen --model models/audio --from-data data/audio.dat --record 3
```

- Reads the geometry from `config.txt`, extracts features on the host,
  projects through `w_aud`, samples from `logits_last_prefix` starting at
  the BOS row, and stops on PAD.
- `--expect "<caption>"` prints `match: PASS` or `match: FAIL`, so the
  result can be recorded as evidence through `llm8-kb`.
- Input accepts mono PCM `.wav` (16-bit or f32, 16 kHz) and the dataset
  record replay path.

### 7.3 Group targets

| Target | Action |
|---|---|
| `make audio-corpus` | `audio_corpus.py --out llm8-trainer/data/audio.dat` |
| `make audio-tiny` | Train the tiny demo on `models/audio` |
| `make audio-gpu` | Same run with `--gpu` |
| `make listen AUDIO=...` | Caption one clip with `models/audio` |

### 7.4 Dataset extractor (`llm8-corpus/extractors/audio_corpus.py`)

- `--out` (default `data/audio.dat`), `--rate --win --hop --bins
  --patch-frames` (defaults 16000 400 160 8 4).
- With no `--audio`, writes the deterministic synthetic demo: short pure
  tones at fixed frequencies and a tone pair, captions of the form
  `tone=440hz level=mid` and `tones=440+660hz`. The tiny model memorizes them
  and proves the loop end to end, like the image and Rust demos.
- With `--audio <dir>`, reads each mono `.wav` paired with a `.txt` caption
  of the same stem, validates sample rate and monotonicity, and writes the
  records.

## 8. Verification Gates

| Gate | Repo | Proves |
|---|---|---|
| `tests/audio_frontend.rs` | `llm8-trainer` | Frame extraction matches a reference DFT/mel oracle on tones and edge lengths |
| `tests/audio_gradcheck.rs` | `llm8-trainer` | Finite-difference agreement for `w_aud`, the ignore mask, and the routing |
| `tests/audio_overfit.rs` | `llm8-trainer` | A tiny model reduces loss and reproduces tone captions greedily |
| `tests/gpu_audio_step.rs` | `llm8-trainer` | Device step with an audio prefix matches the CPU model; skips without CUDA |
| `tests/gradcheck.rs`, `tests/gpu_step.rs`, `tests/vision_*` | `llm8-trainer` | Existing text and vision paths unchanged |
| `make check` | `llm8-corpus` | Extractor syntax; the synthetic writer round-trips through the reader |

## 9. Delivery Map

| ID | Story | Repo | Estimate |
|---|---|---|---|
| AUD-1 | `AudioSpec`, frame front end (STFT magnitude), `audio.dat` reader/writer, batch packing | `llm8-trainer`, `llm8-corpus` | M |
| AUD-2 | `ModalityHead` generalization, `Model::new_with_audio`, audio gradcheck | `llm8-trainer` | M |
| AUD-3 | `--audio` training, `listen` subcommand, checkpoint keys, Make targets, overfit gate | `llm8-trainer`, `llm8` | M |
| AUD-4 | Device frame front end kernel (window + DFT/mel + log) | `llm8-cuda` | S |
| AUD-5 | Mel filterbank option and per-clip standardization in the front end | `llm8-trainer` | S |
| AUD-6 | Option A: codec token range in the vocabulary, tokenizer side, generation loop | `llm8-trainer` | M |
| AUD-7 | Option B: continuous output head (CPU + CUDA backward, spectral loss, `synthesize`) | `llm8-trainer`, `llm8-cuda` | L |

## 10. Risks and Open Points

- **Prefix length.** A 1 s clip at 16 kHz with `win=400, hop=160` yields ~99
  frames; with `patch_frames=4` that is ~25 prefix rows, which fits a
  `max_seq` of 48 for short captions but not long recordings. Longer clips
  need a smaller feature stride or a frame-subsampling projection; that is a
  tuning parameter, not a design change.
- **Front-end standardization.** Per-clip mean/variance makes the model
  robust to loudness but needs the same statistic at inference; it is
  computed from the clip being captioned, so train and inference match.
- **Codec vocabulary size.** Option A grows the tied table by the codec
  vocabulary; at the demo sizes that is fine, at scale the output matrix
  cost grows linearly with the codec vocabulary and may push toward Option B.
- **No real speech corpus.** The demo proves the mechanics on tones. A real
  dataset is needed before any quality claim, the same way the Rust demo
  proves the text loop but not model quality.
- **Shared head.** A model should carry one modality prefix (vision or
  audio). Supporting both at once is a later story if it is ever needed.
