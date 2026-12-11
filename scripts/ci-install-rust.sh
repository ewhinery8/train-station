#!/bin/bash
# Install the toolchain pinned in rust-toolchain.toml with rustup (CI runners).
# Usage: scripts/ci-install-rust.sh [TARGET ...]
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# Strip CR: Windows runners may check the file out with CRLF line endings.
channel=$(tr -d '\r' < "$repository/rust-toolchain.toml" | sed -n 's/^channel = "\(.*\)"$/\1/p')
if [[ -z $channel ]]; then
  echo "ci-install-rust: no channel in rust-toolchain.toml" >&2
  exit 1
fi

if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
    sh -s -- -y --default-toolchain none --profile minimal
  cargo_bin="$HOME/.cargo/bin"
  export PATH="$cargo_bin:$PATH"
  if [[ -n ${GITHUB_PATH:-} ]]; then
    echo "$cargo_bin" >> "$GITHUB_PATH"
  fi
fi

targets=()
for target in "$@"; do
  targets+=(--target "$target")
done
rustup toolchain install "$channel" --profile minimal --component rustfmt,clippy ${targets[@]+"${targets[@]}"}
rustup show active-toolchain
rustc --version --verbose
