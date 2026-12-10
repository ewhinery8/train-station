# Contributing to Train Station

Clear, fast and simple. This guide keeps contributions consistent and easy to review.

## Basics
- Be respectful. We follow the Rust Code of Conduct.
- Target performance and safety. Every workspace crate stays free of third-party crate dependencies
  (normal, dev, build and target-specific); `tests/zero_dependencies.rs` in the validation crate enforces it.
- Prefer simple solutions over complex abstractions.

## Workflow
1. Fork and clone the repo.
2. Create a branch from an up-to-date `master` named `<type>/<short-description>`. The type is
   `feat`, `fix`, `perf`, `docs`, `refactor`, `test` or `chore` and matches the commit type; the
   description is lowercase words joined by hyphens, with no issue number (`feat/tensor-broadcasting`,
   `fix/gradient-accumulation`). `scripts/create-branch.sh <type> <description>` checks the name and
   creates the branch.
3. Commit using Conventional Commits, for example `feat: add broadcasting for add`. `.gitmessage` is
   a commit template (`git config commit.template .gitmessage`).
4. Push and open a pull request to `master`. CI runs on every push to a typed branch and on the pull request.

## Workspace

The root is a virtual Cargo workspace; run every command from the repository root. Bare root Cargo
commands select only the core package.

| Path | Package | Published |
|---|---|---|
| `crates/train-station/` | `train-station`, the library (`train_station`) | Yes |
| `crates/train-station-examples/` | Tutorial programs, building blocks and their PyTorch twins | No |
| `crates/train-station-validation/` | Correctness validation and benchmarks against LibTorch and PyTorch | No |
| `docs/` | Tutorials, the generated support ledger and numerics notes | |

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.98.1, edition 2024); rustup installs it on first
use. Formatting is `rustfmt.toml`; lints are `clippy.toml` and `[workspace.lints]` in `Cargo.toml`.

## Before opening a PR

Run the checks that cover your change. CI runs these and the full test suites
(`.github/workflows/`).

```bash
cargo fmt --all --check
cargo clippy --locked -p train-station --lib --all-features -- -D warnings
cargo clippy --locked -p train-station-examples -p train-station-validation --all-targets -- -D warnings
cargo test --locked --profile examples-test -p train-station --lib <module::path> -- --test-threads=1
cargo test --locked --profile examples-test -p train-station --test <target> -- --test-threads=1
cargo test --locked --profile examples-test -p train-station-validation --test zero_dependencies
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p train-station --all-features
```

Tests run optimized in the `examples-test` profile (root `Cargo.toml`): release optimization without
the per-executable thin-LTO link that makes `--release` test binaries take minutes each to link.
Debug assertions are off in that profile; run a debug `cargo test` as well when a change relies on them.
Run the core and validation tests with `-- --test-threads=1` (CI does): tests that force a team size
need the process-wide worker budget to themselves.

- Feature combinations: `cargo check -p train-station` with `--no-default-features`, `--features io`,
  `--features cuda` and `--all-features`.
- Examples always run optimized: programs with `cargo run --release -p train-station-examples --bin <name>`,
  tests with `cargo test --profile examples-test -p train-station-examples --test <name>`. Unoptimized
  Train Station code is about 25 times slower. `scripts/test-examples.sh` runs every program.
- Tensor operations: validate against LibTorch with `train-station-validation`
  (see `crates/train-station-validation/README.md`), one operation at a time.
- If you change the operation catalog, regenerate the support ledger:
  `cargo run --release -p train-station-validation --bin train-station-validate -- ledger`
  (CI runs it with `--check`).
- Add tests for critical behavior and fixes. Document public APIs with short, runnable examples.
- For performance work, include timings from release builds (`--release`) on an otherwise idle
  host, against the previous build and the matching LibTorch work.

## Performance
- Optimize hot paths. Minimize allocations, copies and synchronization.
- Use SIMD where it clearly helps; always keep the scalar body. x86 features are detected at run time.

## Documentation
- Keep rustdoc concise and example-driven. The package README is the crate's front page on docs.rs.
- Document safety for any unsafe code (`undocumented_unsafe_blocks` is denied).

## Commit messages
Use Conventional Commits. Examples:
```text
feat: add matmul with batched broadcasting
fix: correct gradient for slice views
perf: speed up add by avoiding extra allocations
docs: document iterator API with examples
```

### Expected format (for CHANGELOG rendering)

`scripts/prepare-release.sh` generates changelog entries from commit messages:

**Subject line:** Conventional prefixes are stripped since section headers indicate the type
- `feat: add new feature` → `- add new feature` (in Added section)
- `feat!: breaking change` → `- breaking change` (in Added section)
- `fix(scope): fix bug` → `- fix bug` (in Fixed section)
- `perf: improve performance` → `- improve performance` (in Performance section)

**Breaking Changes section:** Shows the `BREAKING CHANGE:` paragraph or the stripped subject
- `feat!: breaking change` with `BREAKING CHANGE: API changed` → `- API changed`
- `feat!: breaking change` without `BREAKING CHANGE:` block → `- breaking change`

**Body (optional):** A `- ` bullet list or short paragraphs. Each item or paragraph becomes one
indented bullet under the subject; wrapped lines are joined, and `Co-Authored-By` and
`Signed-off-by` trailers are left out.
```text
feat: add capacity-aware views

- check view bounds against the real allocation
- document the padding rules
```

**Changelog sections generated:**
- `feat` commits → **Added** section
- `fix` commits → **Fixed** section
- `perf` commits → **Performance** section
- `docs` commits → **Documentation** section
- `chore` commits → **Maintenance** section
- `!` before the colon (`feat!:`, `fix(scope)!:`) → **Breaking Changes** section (in addition to the type section)
- Other types → **Other Changes** section

Notes written by hand under `## [Unreleased]` in `CHANGELOG.md` (for example migration notes)
move into the release section ahead of the generated entries; a hand-written section with the same
heading as a generated one, such as `### Added`, is merged with it.
`scripts/add-changelog-entry.sh <type> <description>` adds a one-line entry to the Added, Changed,
Fixed, Performance or Security section.

## Issue reports and feature requests
- Describe the problem, steps to reproduce, and expected behavior.
- Include OS, Rust version, and feature flags if relevant.
- For features, explain the use case and proposed API.

## Maintainers: releases
1. On the release branch, bump `version` in `[workspace.package]` of the root `Cargo.toml` and
   commit the refreshed `Cargo.lock` (CI builds with `--locked`).
2. Run `scripts/prepare-release.sh` and commit the result (`chore: release version X.Y.Z`).
3. Push the branch, open a pull request and wait for every CI workflow to pass.
4. Squash-merge into `master`; use a Conventional Commit title (`feat!:` with a `BREAKING CHANGE:`
   footer for a breaking release).
5. Tag the merge commit `vX.Y.Z` and push the tag. `release.yml` creates the GitHub release from the
   tag's CHANGELOG section.
6. Publish to crates.io by running the manual **Publish** workflow (`publish.yml`) with the tag. It runs
   in the `crates-io` environment and needs the `CARGO_REGISTRY_TOKEN` secret.

## License
By contributing, you agree your code is licensed under MIT or Apache-2.0, at your option.

Thank you for contributing to Train Station.
