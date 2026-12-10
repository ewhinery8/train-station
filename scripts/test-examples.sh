#!/bin/bash
set -euo pipefail

# Run every tutorial program of train-station-examples in release mode and report a summary.
# Usage:
#   scripts/test-examples.sh [--cuda] [--output DIRECTORY]
#
# Programs are discovered from the [[bin]] entries of crates/train-station-examples/Cargo.toml.
# Programs with required features (gpu_fusion needs `cuda`) run only with --cuda. Each program
# ends with its own check that it learned or matched its expectations; a non-zero exit fails it.
# Programs always run with --release: debug builds are about 25 times slower.

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
MANIFEST="$ROOT_DIR/crates/train-station-examples/Cargo.toml"
OUTPUT_DIR="${TMPDIR:-/tmp}/train-station-examples"
CUDA=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda)
      CUDA=1; shift ;;
    --output)
      OUTPUT_DIR=${2:?--output needs a directory}; shift 2 ;;
    *)
      echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

cd "$ROOT_DIR"

echo "===> Discovering programs from $MANIFEST"
# One line per [[bin]]: "<name> <required-features or ->".
mapfile -t PROGRAMS < <(awk '
  function flush() { if (name != "") print name, (features == "" ? "-" : features); name = ""; features = "" }
  /^\[\[bin\]\]$/ { flush(); inbin = 1; next }
  /^\[/ { flush(); inbin = 0; next }
  inbin && /^name[[:space:]]*=/ { gsub(/"/, ""); sub(/^.*=[[:space:]]*/, ""); name = $0 }
  inbin && /^required-features[[:space:]]*=/ { gsub(/[]["[:space:]]/, ""); sub(/^.*=/, ""); features = $0 }
  END { flush() }
' "$MANIFEST")

if [[ ${#PROGRAMS[@]} -eq 0 ]]; then
  echo "No programs found in $MANIFEST" >&2
  exit 1
fi

FEATURES=()
if [[ $CUDA -eq 1 ]]; then
  FEATURES=(--features cuda)
fi

echo "===> Building ${#PROGRAMS[@]} programs (release)"
cargo build --release -p train-station-examples --bins ${FEATURES[@]+"${FEATURES[@]}"}

PASSED=()
FAILED=()
SKIPPED=()

echo "===> Running programs (outputs under $OUTPUT_DIR)"
for entry in "${PROGRAMS[@]}"; do
  name=${entry%% *}
  features=${entry#* }
  if [[ $features != "-" && $CUDA -eq 0 ]]; then
    SKIPPED+=("$name (needs --cuda)")
    continue
  fi
  echo "---> $name"
  start=$(date +%s)
  set +e
  "$ROOT_DIR/target/release/$name" --output "$OUTPUT_DIR/$name"
  status=$?
  set -e
  elapsed=$(( $(date +%s) - start ))

  if [[ $status -eq 0 ]]; then
    PASSED+=("$name (${elapsed}s)")
  else
    FAILED+=("$name (exit=$status, ${elapsed}s)")
  fi
done

echo
echo "===> Summary"
echo "Passed (${#PASSED[@]}): ${PASSED[*]:-none}"
if [[ ${#SKIPPED[@]} -gt 0 ]]; then
  echo "Skipped (${#SKIPPED[@]}): ${SKIPPED[*]}"
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "Failed (${#FAILED[@]}):"
  for failure in "${FAILED[@]}"; do echo "  - $failure"; done
  exit 1
fi
echo "All programs passed"
