# Security Policy

## Reporting a vulnerability

Report vulnerabilities privately to the maintainers. Do not open a
public issue for a suspected vulnerability.

## Posture

- **No network surface**: llm8 is a local training and knowledge-tooling
  group; its child repositories ship libraries, CLIs, and corpus scripts,
  never service endpoints.
- **Local artifacts stay local**: corpora, model checkpoints, and the
  knowledge-graph SQLite database are untracked build artifacts.
- **No credentials**: training runs read only local files; nothing here
  stores, forwards, or prints secrets.
- **Scratch work only under the system temp directory**: generated code
  checks run in `/tmp`, never inside any repository.
