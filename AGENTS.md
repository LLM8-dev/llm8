# AGENTS.md - LLM8 Operating Rules

> Binding for all AI agent work opened in the `llm8/` repo group.
> Inherits the platform rules from the aggregation root `../AGENTS.md`
> (the canonical file); this file carries the shared digest below plus
> the llm8-specific facts and invariants. Nothing here loosens a
> platform rule.

## Identity and kind

- Domain unit: **vertical** (tooling group). GitHub org: `LLM8-dev`.
- Repositories: public, Apache-2.0.
- Group version: `VERSION` = `1.0.0`.
- Registry: none. This group ships no services - it is a training and
  knowledge tooling group, so there is no `catalog.json`, no binary
  registration, and no fleet lifecycle.

## Repository map

| Repo | Role |
|---|---|
| `llm8/` | Group root (this repo): Makefile, docs |
| `llm8-cuda/` | Hand-written CUDA kernels and device wrapper |
| `llm8-trainer/` | Hand-written transformer: train, score, write (text), vision prefix |
| `llm8-kb/` | SQLite knowledge graph, CLI, and seed YAML |
| `llm8-corpus/` | Corpus and error-index extractors (bundled Rust sample) |

## Build, run, and enroll

- Build every child through the group Makefile (`make build`), or a single
  child through its own Makefile (`make -C llm8-trainer build`).
- Corpus extraction runs in `llm8-corpus`; outputs land in the consumer
  repos (`llm8-trainer/data/`, `llm8-kb/seeds/`).
- There is no enrollment: no services are registered anywhere.

## Registration contract

- None. No `service-registration.json`, no `catalog.json`.

## Testing

- Rust children: `make test` (cargo test), `make lint` (cargo fmt check).
- GPU tests skip with a diagnostic when no CUDA device is present; GPU
  benchmark tests do the same.
- `llm8-corpus`: `make check` (python syntax).

## Group invariants

- Child repositories are independent git checkouts on disk, never
  submodules.
- Cross-repo code dependencies are pinned by git tag (`llm8-trainer` pins
  `llm8-cuda` at `v1.0.0`); never local path dependencies.
- Corpora, model checkpoints, and the kb SQLite database are local
  artifacts and stay untracked.
- Generated code checks run in `/tmp`, never inside a repository.
- The trainer's math is hand-written on both CPU and GPU: `cudarc` is a
  driver binding only, no BLAS and no ML crates.
- The trainer is language- and domain-agnostic: any plain-text corpus is a
  valid training input. Rust source, `cargo check`, and the `rustc` error
  extractor are the bundled demonstration target, not a trainer constraint.
- No specific GPU model, vendor, memory size or toolkit version in any
  artifact, commit message, benchmark table or PR text. Describe the device
  generically ("a CUDA-capable device", "the dev GPU"); measurements state the
  shape and the ratio, never the card. Toolkit-version features in a crate
  manifest are a version floor, not a hardware pin, and stay vendor-neutral.

## Documentation map

| Document | Audience | Content |
|---|---|---|
| `README.md` (group) | Evaluators / newcomers | What the group is, repo map, commands |
| `design/llm8-vision-design.md` | Maintainers | Vision prefix design (VIS): patch projection, ignore-masked loss, prefix mask, device parity |
| `design/llm8-audio-design.md` | Maintainers | Audio prefix design (AUD): frame front end, output head options |
| `llm8-cuda/README.md` | Maintainers | Kernels, verification tables, tags |
| `llm8-trainer/README.md` | Maintainers | Trainer architecture, commands, gates |
| `llm8-kb/README.md` | Integrators | Schema, CLI surface |
| `llm8-corpus/README.md` | Integrators | Extractor scripts and flags |

<!-- AGENTS-DIGEST-START -->
## Platform Rules Digest

The binding rule set, restated compactly. This block is the embeddable
source of truth: every domain-unit group (`{group}/AGENTS.md` in each
vertical and extension repo) carries it verbatim - verified by
`scripts/check-agents-md.sh`. The sections below the digest expand these
rules; when the digest and a long section disagree, the long section wins
and the digest is repaired.

- **English only** in all communication and all written artifacts.
- **No em/en-dash** (U+2014/U+2013) in any repo artifact - use a spaced
  plain hyphen. Range and compound hyphens keep plain `-`.
- **No machine-absolute paths** (`/home/...`, `/Users/...`, drive letters)
  in any artifact - repo-relative or runtime-resolved references only;
  dependency pins by git tag, never local path deps or `[patch]` shims.
- **Scratch files only under `/tmp/`** (system temp, never tracked); never
  pipe raw output into the transcript - redirect to a `/tmp/` file, then
  read a small window.
- **Terminal discipline**: no `!` inside double quotes; check every
  command's result before continuing; chain defensively.
- **Design-first**: no implementation without a design-doc update + a
  `backlog.md` story + the service `README.md`/`DESIGN.md`/`BUSINESS.md`
  refresh, in the same change as the code. Comments reference `DESIGN.md`.
- **Documentation follows `documents.md`**: greenfield, reality over plans,
  no migrations/history/dates in docs, rustdoc standard for public items.
- **No service counts and no implementation-language names** in doc/site
  prose ("eleven services", "Rust service", "Built with Rust" badges are
  banned); literal make targets, file names, and code-fence hints are fine.
- **Target state only** - no phases, waves, transitional defaults, or
  partial ships.
- **SDK version discipline**: platform SDK is `1.0.x`; only the patch
  component changes without owner approval; pins propagate by git tag.
- **Event names**: `vertical:service:resource:operation`, colon-separated,
  no dots. Scope names follow the same shape.
- **Zero vertical references in the platform group**; verticals never touch
  the platform database; every cross-service edge rides one of the four
  planes (`acme`/`auth`/`sys`/`bus`), one-way, never on the request path.
- **Restarts/deploys only via the group Makefile wrappers** (Sentin8:Captain
  under the hood); no `pkill`/`kill`/direct CLI when a make target exists.
- **Compile only via make targets** (`make build` at group root, the
  service repo's `make build`); never run `cargo build/check/clippy`
  directly; a warning-emitting build is not acceptable.
- **No migration code** - greenfield; change the `CREATE TABLE` schema and
  structs, re-run init; `sqlx::query!` caches are committed per repo.
- **E2E is UI-only** through the browser + BFF proxy; no direct SQL, no
  direct backend calls, no auth bypass in tests.
- **Tenant isolation is mandatory**: RLS + `FORCE ROW LEVEL SECURITY` on
  every tenant table, `set_tenant_context` awaited on the same connection,
  explicit `env_id` filters, Shield (`sentin8-policy`) decides authorization
  from live-resolved roles, `scope` only pre-filters.
- **Persistence via Sentin8:DB / Sentin8:Storage only**; secrets as
  references; capped connection pools; each service its own schema, its own
  PostgreSQL role - cross-schema reads declared `cross_schema_grants`,
  never blanket.
- **Service data access order**: membus refresh → Bus event → owner HTTP
  API; never another service's tables; events self-contained in payload;
  triggers declared in `vertical-registry.json`, registered at enroll.
- **Domains derive from `SENTIN8_DOMAIN`** - nothing hardcoded; Sentin8:Proxy
  is the single ingress; post-quantum TLS exclusive via `sentin8-tls`.
- **Flutter**: one shared package (`sentin8/sentin8-flutter`); apps never
  call backends directly - always `Bff8ApiClient` through Sentin8:BFF.
- **Group repos**: services/apps are sibling child repos, facade SDKs are
  separate tag-pinned git repos; registration via `catalog.json` +
  `service-registration.json` + the binary's `--print-registration`, applied
  by `sentin8-cli vertical init` / `vertical enroll`.
<!-- AGENTS-DIGEST-END -->
