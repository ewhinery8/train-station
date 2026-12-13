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

CI (`.github/workflows/ci.yml`) runs on every pull request. These are its main checks; run the
ones your change touches.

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
  train-station-validation -- --test-threads=1`. CI runs only its `zero_dependencies` test.
- **Changed an operation:** check it against LibTorch ([validation](docs/validation.md)). Changed
  the operation catalog: regenerate the ledger (the last command without `--check`).
- **Performance work:** include `--release` timings against the previous build.
- **Also in CI:** the PR title, `cargo check` of each feature set (`--no-default-features`, alone
  and with `io` or `cuda`, and `--all-features`), clippy for ARM64, the core tests without the
  `parallel` feature, the packaged crate (`scripts/verify-package.sh` and `cargo publish
  --dry-run`), the core tests on Linux ARM64, macOS and Windows, and compile checks for x86-64
  macOS and musl Linux.

## Branches

`<type>/<short-description>` from an up-to-date `master`: type is `feat`, `fix`, `perf`, `docs`,
`refactor`, `test` or `chore`; the description is lowercase words and hyphens
(`feat/tensor-broadcasting`). `scripts/create-branch.sh <type> <description>` checks and creates it.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/). A PR title uses the same format (CI
checks it) and becomes the squash commit on `master`.

```text
<type>[(scope)][!]: <description>

[- body as a bullet list or short paragraphs]

[BREAKING CHANGE: <what changed and how to migrate>]
```

- Present tense, lowercase first letter, no trailing period; the type matches the branch prefix.
- `scripts/prepare-release.sh` turns the commits on a release branch into changelog entries, so
  the format matters: `feat` Added, `fix` Fixed, `perf` Performance, `docs` Documentation, `chore`
  Maintenance, other types Other changes. `!` before the colon or a `BREAKING CHANGE:` footer
  also lists the commit under Breaking changes, with the footer text when there is one.
- The prefix is stripped from the subject and its first letter capitalized. Each body bullet or
  paragraph becomes one indented bullet; `Co-Authored-By` and `Signed-off-by` trailers are
  dropped. Merge commits and the `chore: release version X.Y.Z` commit are not listed.

## Changelog

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/). The GitHub
release notes are the version's section, copied when the tag is pushed: wrapped lines are joined
and repository-relative links point at the tag, so write links inline (`[text](docs/x.md)`).

- A PR merged before the release branch is cut is not among that branch's commits: add its entry
  under `## [Unreleased]` in the same PR with `scripts/add-changelog-entry.sh <type>
  "<description>"` (types: `added`, `changed`, `fixed`, `performance`, `security`, `breaking`,
  `docs`, `maintenance`), or write it by hand.
- At release, `scripts/prepare-release.sh` moves the `[Unreleased]` notes into the new version
  section, adds the commit entries below them and resets `[Unreleased]`. Empty sections are left
  out.
- Both scripts change only `CHANGELOG.md`, commit nothing and never rewrite a released section:
  each builds the new file beside the original and replaces it only after checking that everything
  it must not touch is byte-identical. `prepare-release.sh` also checks that no `[Unreleased]`
  line is lost, and refuses to start when `CHANGELOG.md` has uncommitted changes, has no
  `## [Unreleased]` heading or already has the version's section. Undo a run with
  `git checkout -- CHANGELOG.md`.

## Documentation

Docs live in [`docs/`](docs/README.md). Update the relevant doc in the same PR as any behaviour
change. API details belong in rustdoc: short, with runnable examples; document the safety of every
`unsafe` block.

## Releases (maintainers)

1. On the release branch, bump `version` in `[workspace.package]` of the root `Cargo.toml` and
   refresh `Cargo.lock` (`cargo update --workspace`).
2. Run `scripts/prepare-release.sh` and review the new `CHANGELOG.md` section (`git diff
   CHANGELOG.md`; undo with `git checkout -- CHANGELOG.md`). A section already written by hand
   needs no script, and the script refuses to add a second one. Commit `Cargo.toml`, `Cargo.lock`
   and `CHANGELOG.md` as `chore: release version X.Y.Z`.
3. Open a PR with a Conventional Commit title, wait for every CI job and squash-merge it.
4. Tag the merge commit and push the tag: `git tag -a vX.Y.Z -m "Train Station X.Y.Z"`, then
   `git push origin vX.Y.Z`. `release.yml` checks that the tag matches the workspace version and
   is on `master`, then creates the GitHub release from the version's `CHANGELOG.md` section.
5. Publish to crates.io: run the **Publish** workflow (`publish.yml`) from `master` with the tag
   as input. It runs in the `crates-io` environment and waits for its reviewer.

## License

By contributing, you agree that your work is licensed under MIT or Apache-2.0, at your option.
