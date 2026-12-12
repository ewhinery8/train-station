# Contributing to Train Station

Small, focused pull requests against `master`, checked locally the way CI checks them.

## Issues

Use the [issue forms](https://github.com/ewhinery8/train-station/issues/new/choose): a bug report
needs a minimal reproduction, the version, features and environment; a feature request names the
PyTorch equivalent when there is one. Report security issues privately ([SECURITY.md](SECURITY.md)).
For a large change, open an issue first so the design can be agreed before the PR.

## Setup

Using Train Station needs only Cargo. Developing it needs more only for the tasks below; pick the
row you need, each includes the ones above it.

| To work on | You need | Guide |
|---|---|---|
| The library, its tests and the examples | Rust (pinned in `rust-toolchain.toml`: 1.98.1 with rustfmt and clippy; rustup installs it on first use) | this page |
| The PyTorch twins and timing comparison | Python 3.12 with `venv` and the PyTorch wheel | [Validation: Python environment](docs/validation.md#python-environment), [PyTorch twins](docs/performance.md#pytorch-twins) |
| Checking operations against LibTorch, benchmarks | LibTorch 2.14.0 (CUDA 13.2 build), CMake 3.18+, a C++20 compiler, the CUDA 13.2 toolkit (build only) | [Validation: reference setup](docs/validation.md#reference-setup) |
| The CUDA provider | A CUDA 13 driver and NVRTC 13.x at run time; no toolkit to build | [CUDA](docs/cuda.md) |

- Run every command from the repository root. Builds use the default `target/` directory.
- Formatting is `rustfmt.toml`; lints are `clippy.toml` and `[workspace.lints]`.
- The workspace has no third-party crate dependencies; `tests/zero_dependencies.rs` in the
  validation crate enforces it.
- Run an example: `cargo run --release -p train-station-examples --bin <name>` (the programs are in
  `crates/train-station-examples/src/bin/`; `scripts/test-examples.sh` runs them all).
- Optional: `git config commit.template .gitmessage`.

## Before opening a PR

CI (`.github/workflows/ci.yml`) runs these on every pull request; run the ones your change touches.

```bash
cargo fmt --all --check
cargo clippy --locked -p train-station --all-targets --all-features -- -D warnings
cargo clippy --locked -p train-station-examples -p train-station-validation --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p train-station --all-features
cargo test --locked --profile examples -p train-station --features io --lib --tests -- --test-threads=1
cargo test --locked --profile examples -p train-station --all-features --doc
cargo test --locked --profile examples -p train-station-examples --lib --tests
cargo test --locked --profile examples -p train-station-examples --doc   # README code
cargo run --locked --profile examples -p train-station-validation --bin train-station-validate -- ledger --check
```

- **Profiles.** Tests use `--profile examples` (release optimization without LTO). Programs,
  benchmarks and published timings use `--release` on an idle host.
- **Core tests** need `-- --test-threads=1`: the CPU worker budget is process-wide.
- **Validation crate** changes: also run `cargo test --locked --profile examples -p
  train-station-validation -- --test-threads=1`. It is not run in CI.
- **Changed an operation:** check it against LibTorch ([validation](docs/validation.md)). Changed
  the operation catalog: regenerate the ledger (the last command without `--check`).
- **Performance work:** include `--release` timings against the previous build.

## Branches

`<type>/<short-description>` from an up-to-date `master`: type is `feat`, `fix`, `perf`, `docs`,
`refactor`, `test` or `chore`; the description is lowercase words and hyphens
(`feat/tensor-broadcasting`). `scripts/create-branch.sh <type> <description>` checks and creates it.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/). `scripts/prepare-release.sh` builds
the changelog from them, so the format matters:

```text
<type>[(scope)][!]: <description>

[- body as a bullet list or short paragraphs]

[BREAKING CHANGE: <what changed and how to migrate>]
```

- Present tense, lowercase first letter, no trailing period; the type matches the branch prefix.
- Sections: `feat` Added, `fix` Fixed, `perf` Performance, `docs` Documentation, `chore`
  Maintenance, other types Other Changes. `!` before the colon also lists the commit under
  Breaking Changes, using the `BREAKING CHANGE:` text when present.
- The prefix is stripped from the subject. Each body bullet or paragraph becomes one indented
  bullet; `Co-Authored-By` and `Signed-off-by` trailers are dropped.
- Hand-written notes under `## [Unreleased]` in `CHANGELOG.md` move into the release section;
  `scripts/add-changelog-entry.sh <type> <description>` adds a one-line entry.

## Documentation

Docs live in [`docs/`](docs/README.md). Update the relevant doc in the same PR as any behaviour
change. API details belong in rustdoc: short, with runnable examples; document the safety of every
`unsafe` block.

## Releases (maintainers)

1. On the release branch, bump `version` in `[workspace.package]` of the root `Cargo.toml`, commit
   the refreshed `Cargo.lock`, run `scripts/prepare-release.sh` and commit `chore: release version
   X.Y.Z`.
2. Open a PR, wait for every workflow, and squash-merge with a Conventional Commit title.
3. Tag the merge commit `vX.Y.Z` and push it: `release.yml` creates the GitHub release from the
   tag's `CHANGELOG.md` section.
4. Publish with the manual **Publish** workflow (`publish.yml`) and the tag.

## License

By contributing, you agree that your work is licensed under MIT or Apache-2.0, at your option.
