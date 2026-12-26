# LLM8

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A knowledge-driven path to a small LLM, trained from scratch with a
hand-written trainer (Path 2: no ML crates in the training path).

The trainer is **language- and domain-agnostic**: it learns from any
plain-text corpus. The bundled seed corpus is Rust source code, and the
optional `--check` gate compiles generated Rust with `cargo check`, so the
whole loop is proven end to end on one concrete target without specializing
the trainer.

Two halves:

1. **`llm8-kb`** - a SQLite knowledge graph that drives decisions, prompt
   packs, and eval feedback.
2. **`llm8-trainer`** - a hand-written transformer that trains on a text
   corpus and *generates* samples, backed by the hand-written CUDA kernels
   in **`llm8-cuda`**.

## 1. Repository map

| Repository | Role |
|---|---|
| `llm8` | Group root: docs, AGENTS.md, and the group Makefile |
| `llm8-cuda` | Hand-written CUDA kernels and device wrapper |
| `llm8-trainer` | Transformer: train, score, write (any text corpus), vision prefix |
| `llm8-kb` | SQLite knowledge graph, CLI, and seed YAML |
| `llm8-corpus` | Corpus and error-index extractors (bundled Rust sample) |

Child repositories are independent git checkouts placed alongside on disk
(never submodules). `llm8-trainer` pins `llm8-cuda` by git tag.

```mermaid
graph LR
    CUDA["llm8-cuda<br/>kernels + device"] -->|"tag v1.0.0"| TR["llm8-trainer<br/>train / score / write"]
    CORP["llm8-corpus<br/>extractors"] -->|"data/*.txt"| TR
    CORP -->|"seeds/error_codes.yaml"| KB["llm8-kb<br/>graph + CLI"]
    GRP["llm8<br/>group root"]
```

## 2. What works

| Capability | Command |
|---|---|
| Train on any plain-text corpus | `make smoke` / `make rust-tiny` / `make rust-train` |
| **Generate text** | `make write PROMPT="// task: square "` |
| **Caption an image (vision prefix)** | `make vision-tiny` then `make caption IMAGE=...` |
| Verify generated Rust compiles | `... write ... --check` (adds `cargo check`) |
| Teacher-forced accuracy probe | `trainer score --model <dir> --text "..."` |
| KB graph, FTS, decisions | `make seeds` + `kb decide/query` |
| Prompt packs for small models | `make pack TAGS="--tag=ownership"` |
| Build results -> evidence | `kb eval <dir> --credit=<node-id>` |
| rustc errors -> graph | `make errors` |

The `rust-*` targets and the Rust seed corpus are the bundled demonstration
for the trainer; feeding a different `--data` file trains on any other text
without code changes.

## 3. Quick start

```sh
make rust-tiny          # train a small model on the bundled Rust demo corpus
make write PROMPT="// task: square "     # sample, then cargo-check it
```

Real output from the tiny model:

```rust
fn square(x: i32) -> i32 { x * x }        # check: PASS
```

## 4. The write loop

```mermaid
flowchart LR
    P["prompt<br/>// task: square "] --> T[trainer write]
    T -->|sample tokens| C[generated text]
    C -->|--check| CC{compile check<br/>Rust demo}
    CC -->|pass| OK[record: keep]
    CC -->|fail| KB[(kb)]
    OK --> KB
    KB -->|confidence| PACK[prompt packs]
```

`--check` writes the generated code into a scratch crate under `/tmp` and runs
`cargo check`. The pass/fail is exactly the value `kb eval` records, so
generation results feed the same learning loop as everything else. For a
non-code corpus, omit `--check` and score or inspect the generated text
directly.

## 5. GPU

The trainer's math is hand-written, so the GPU path is too: `llm8-cuda` uses
`cudarc` only as a CUDA driver + NVRTC binding, and every kernel is f32 CUDA
C compiled at runtime. The attention kernel does forward and backward (d_q,
d_k, d_v); the finite-difference gate agrees to 0.08% on device.

The full device backend (`device_model`) keeps every parameter, gradient and
AdamW moment resident and chains the verified kernels for a whole training
step. The correctness gate compares GPU to CPU at identical weights; the
benchmark measures end-to-end speedup:

```sh
make gpu-step      # GPU step vs CPU: correctness gate
make bench-step    # full-step GPU vs CPU speedup
```

There is deliberately no CPU fallback when `--gpu` is requested: if no CUDA
device is present the run errors rather than running ~100x slower silently.
Kernel launches are async; timing code calls `ctx.synchronize()` before
stopping the clock.

## 6. Knowledge base

`llm8-kb` stores `nodes(id, type, title, body, confidence, valid_for, source)`
with types `decision | option | pitfall | artifact | criterion`, and
`edges(from_id, to_id, kind, weight)` with kinds
`constrains | has_option | guards | supersedes | requires`, plus append-only
outcomes, tags, and FTS5 prefix search. Confidence moves by
`c += 0.05*(1-c)` on pass and `c *= 0.9` on fail, so evidence flips rankings.

## 7. Group commands

| Command | Runs in |
|---|---|
| `make build`, `make release`, `make test`, `make lint` | every child repo |
| `make cuda-test`, `cuda-bench`, `cuda-grad` | `llm8-cuda` |
| `make smoke`, `rust-tiny`, `rust-train`, `rust-train-big`, `rust-gpu`, `write`, `gpu-step`, `bench-step` | `llm8-trainer` |
| `make corpus`, `rust-corpus`, `rust-corpus-big`, `errors` | `llm8-corpus` |
| `make seeds`, `pack` | `llm8-kb` |
| `make vision-corpus`, `vision-tiny`, `vision-gpu`, `caption` | `llm8-corpus` + `llm8-trainer` |

Corpora (`data/`) and checkpoints (`models/`) are local artifacts and stay
untracked in `llm8-trainer`.

## 8. Documentation map

| Document | Audience | Content |
|---|---|---|
| `README.md` (this file) | Evaluators / newcomers | What the group is, repo map, commands |
| `AGENTS.md` | Agents and maintainers | Operating rules, group invariants |
| `design/llm8-vision-design.md` | Maintainers | Vision prefix design: patch projection, ignore-masked caption loss, prefix mask, device parity |
| `design/llm8-audio-design.md` | Maintainers | Audio prefix design: frame front end, output head options |

---

**Architecture & Design:** LLM8 and its underlying concepts were designed by
[Hamid Jahanzad](https://www.linkedin.com/in/hamidjahanzad/).
