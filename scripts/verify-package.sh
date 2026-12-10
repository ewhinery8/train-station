#!/bin/bash
# Verify the packaged `train-station` crate as an external consumer would install it.
#
# Usage: scripts/verify-package.sh [STAGE_DIRECTORY]
#
# Packages the core crate, serves the tarball from an isolated local registry, and runs
# scripts/package-consumer/installed.rs from a fresh consumer outside the workspace: default
# features, no default features, `io`, `cuda` (build only unless PACKAGE_CUDA_EXPECT is
# `unavailable` or `native`), clippy, and the recommended release and dev profiles. It then checks
# that the consumer resolved exactly the packaged tarball. Nothing is published and no network
# access is needed. Run from a clean checkout; build outputs use the workspace's target/.
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repository"

stage=${1:-$(mktemp -d "${TMPDIR:-/tmp}/train-station-package.XXXXXX")}
mkdir -p "$stage"
stage=$(cd -- "$stage" && pwd)

toolchain=$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)
version=$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"$/\1/p' Cargo.toml)
if [[ -z $toolchain || -z $version ]]; then
  echo "verify-package: cannot read the toolchain or workspace version" >&2
  exit 1
fi
export RUSTUP_TOOLCHAIN=$toolchain
unset CARGO_TARGET_DIR RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

step() {
  printf 'verify-package: %s\n' "$*"
}

step "package train-station $version (toolchain $toolchain, stage $stage)"
cargo package --locked -p train-station
tarball="$repository/target/package/train-station-$version.crate"
cargo package --locked -p train-station --list > "$stage/package-files.txt"
step "$(wc -l < "$stage/package-files.txt") files, $(du -h "$tarball" | cut -f1) compressed"

registry="$stage/registry"
consumer="$stage/consumer"
rm -rf "$registry" "$consumer" "$stage/cargo-home"
mkdir -p "$registry/index/tr/ai" "$consumer/.cargo" "$consumer/tests" "$stage/cargo-home"
cp "$tarball" "$registry/"
checksum=$(sha256sum "$tarball" | cut -d' ' -f1)
printf '%s\n' "{\"name\":\"train-station\",\"vers\":\"$version\",\"deps\":[],\"cksum\":\"$checksum\",\"features\":{\"default\":[\"parallel\"],\"parallel\":[],\"io\":[],\"cuda\":[],\"validation\":[]},\"yanked\":false,\"rust_version\":\"$toolchain\"}" \
  > "$registry/index/tr/ai/train-station"

cat > "$consumer/.cargo/config.toml" <<CONFIG
[source.crates-io]
replace-with = "packaged"
[source.packaged]
local-registry = "$registry"
[build]
target-dir = "$repository/target"
CONFIG
cat > "$consumer/Cargo.toml" <<MANIFEST
[package]
name = "train-station-package-consumer"
version = "0.0.0"
edition = "2024"
publish = false
[workspace]
[features]
default = ["train-station/default"]
io = ["train-station/io"]
cuda = ["train-station/cuda"]
[dependencies]
train-station = { version = "=$version", default-features = false }
MANIFEST
cp scripts/package-consumer/installed.rs "$consumer/tests/installed.rs"

# Run outside the workspace with an isolated Cargo home so no workspace configuration, source
# patch or local LibTorch/CUDA search path participates.
cd -- "$consumer"
export CARGO_HOME="$stage/cargo-home"
unset LIBTORCH LIBTORCH_USE_PYTORCH CMAKE_PREFIX_PATH LD_LIBRARY_PATH
unset CUDA_HOME CUDA_PATH CUDA_DRIVER_LIB_DIR CUDA_NVRTC_LIB_DIR

step "default features"
cargo test --offline --test installed
step "no default features"
cargo test --offline --no-default-features --test installed
step "io"
cargo test --offline --features io --test installed
step "cuda build"
cargo test --offline --features cuda --test installed --no-run
if [[ -n ${PACKAGE_CUDA_EXPECT:-} ]]; then
  step "cuda run (expect $PACKAGE_CUDA_EXPECT)"
  cargo test --offline --features cuda --test installed
fi
step "clippy"
cargo clippy --offline --all-features --test installed -- -D warnings

step "resolution"
packages=$(grep -c '^\[\[package\]\]' Cargo.lock)
if [[ $packages != 2 ]] || ! grep -q "^checksum = \"$checksum\"$" Cargo.lock ||
  ! grep -q '^source = "registry+' Cargo.lock; then
  echo "verify-package: the consumer did not resolve exactly the packaged tarball" >&2
  cat Cargo.lock >&2
  exit 1
fi

step "recommended profiles"
cat >> Cargo.toml <<'PROFILES'
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 16
[profile.dev.package.train-station]
opt-level = 3
PROFILES
cargo test --offline --test installed
cargo test --offline --release --test installed

step "PASS (stage: $stage)"
