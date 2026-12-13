#!/bin/bash
# Verify the packaged `train-station` crate as an external consumer would install it.
#
# Usage: scripts/verify-package.sh [STAGE_DIRECTORY]
#
# Packages the core crate, unpacks the tarball into an isolated vendor directory that replaces
# crates.io, and runs scripts/package-consumer/installed.rs from a fresh consumer outside the
# workspace: default features, no default features, `io` alone, `cuda` (build only unless
# PACKAGE_CUDA_EXPECT is `unavailable` or `native`), clippy, and the recommended release and dev
# profiles. It then checks that the consumer resolved exactly the packaged tarball. Nothing is
# published and no network access is needed. Run from a clean checkout; the consumer builds in
# target/package-consumer.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/verify-package.sh [STAGE_DIRECTORY]

Packages train-station and tests the packaged crate from a fresh consumer outside the workspace.
Nothing is published. Run from a clean checkout.

  STAGE_DIRECTORY  where the vendor directory, the consumer and its Cargo home are created
                   (default: a new temporary directory)

Environment:
  PACKAGE_CUDA_EXPECT  also run the cuda test, expecting `unavailable` (no driver on this host)
                       or `native` (a working GPU); unset, the cuda feature is only built
USAGE
}

fail() {
  printf 'verify-package: %s\n' "$*" >&2
  exit 1
}

step() {
  printf 'verify-package: %s\n' "$*"
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  usage
  exit 0
fi
if [[ $# -gt 1 ]]; then
  usage >&2
  exit 2
fi
case ${PACKAGE_CUDA_EXPECT:-} in
  "" | unavailable | native) ;;
  *) fail "PACKAGE_CUDA_EXPECT must be 'unavailable' or 'native'" ;;
esac

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# A relative stage is relative to the caller's directory, so resolve it before leaving.
stage=${1:-$(mktemp -d "${TMPDIR:-/tmp}/train-station-package.XXXXXX")}
mkdir -p -- "$stage"
stage=$(cd -- "$stage" && pwd)
cd -- "$repository"

toolchain=$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)
version=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"$/\1/p' Cargo.toml)
if [[ -z $toolchain || -z $version ]]; then
  fail "cannot read the toolchain or workspace version"
fi
export RUSTUP_TOOLCHAIN=$toolchain
unset CARGO_TARGET_DIR RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1 # macOS
  fi
}

step "package train-station $version (toolchain $toolchain, stage $stage)"
cargo package --locked -p train-station
tarball="$repository/target/package/train-station-$version.crate"
cargo package --locked -p train-station --list > "$stage/package-files.txt"
step "$(( $(wc -l < "$stage/package-files.txt") )) files, $(du -h "$tarball" | cut -f1) compressed"

# A directory source holding the unpacked tarball replaces crates.io: features, dependencies and
# the Rust version come from the packaged manifest, as they do in the crates.io index.
vendor="$stage/vendor"
consumer="$stage/consumer"
rm -rf "$vendor" "$consumer" "$stage/cargo-home"
mkdir -p "$vendor" "$consumer/.cargo" "$consumer/tests" "$stage/cargo-home"
tar -xzf "$tarball" -C "$vendor"
checksum=$(sha256 "$tarball")
printf '{"files":{},"package":"%s"}\n' "$checksum" \
  > "$vendor/train-station-$version/.cargo-checksum.json"

# Cargo identifies a registry package by name and version alone, so it would reuse the builds of
# an earlier tarball of this version: keep the consumer's build outputs only for this tarball.
build="$repository/target/package-consumer"
if [[ $(cat "$build/tarball.sha256" 2>/dev/null) != "$checksum" ]]; then
  rm -rf "$build"
  mkdir -p "$build"
  echo "$checksum" > "$build/tarball.sha256"
fi

cat > "$consumer/.cargo/config.toml" <<CONFIG
[source.crates-io]
replace-with = "packaged"
[source.packaged]
directory = "$vendor"
[build]
target-dir = "$build"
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
step "io alone"
cargo test --offline --no-default-features --features io --test installed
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
  cat Cargo.lock >&2
  fail "the consumer did not resolve exactly the packaged tarball"
fi

# The profiles docs/getting-started.md recommends to consumers.
step "recommended profiles"
cat >> Cargo.toml <<'PROFILES'
[profile.release]
lto = "thin"
[profile.dev.package.train-station]
opt-level = 3
PROFILES
cargo test --offline --test installed
cargo test --offline --release --test installed

step "PASS (stage: $stage)"
