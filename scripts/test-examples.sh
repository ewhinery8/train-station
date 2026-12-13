#!/bin/bash
# Run every tutorial program of train-station-examples in release mode and report a summary.
#
# Usage: scripts/test-examples.sh [--cuda] [--output DIRECTORY]
#
# Programs are discovered from the [[bin]] entries of crates/train-station-examples/Cargo.toml.
# Programs with required features (gpu_fusion needs `cuda`) run only with --cuda. Each program
# ends with its own check that it learned or matched its expectations; a non-zero exit fails it.
# Programs always run with --release: debug builds are about 25 times slower. Each program writes
# to DIRECTORY/<program> (default: train-station-examples under $TMPDIR or /tmp).
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/test-examples.sh [--cuda] [--output DIRECTORY]

Builds and runs every example program with --release and prints a summary. A program that exits
with a non-zero status fails the run.

  --cuda              also run the programs that need the cuda feature (gpu_fusion)
  --output DIRECTORY  write each program's output to DIRECTORY/<program>
                      (default: train-station-examples under $TMPDIR or /tmp)
USAGE
}

fail() {
  printf 'test-examples: %s\n' "$*" >&2
  exit 1
}

step() {
  printf 'test-examples: %s\n' "$*"
}

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
manifest="$repository/crates/train-station-examples/Cargo.toml"
output="${TMPDIR:-/tmp}/train-station-examples"
cuda=0

while (( $# )); do
  case $1 in
    -h | --help)
      usage
      exit 0
      ;;
    --cuda)
      cuda=1
      shift
      ;;
    --output)
      if (( $# < 2 )); then
        fail "--output needs a directory"
      fi
      output=$2
      shift 2
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

# A relative output directory is relative to the caller's directory, so resolve it before leaving.
mkdir -p -- "$output"
output=$(cd -- "$output" && pwd)
cd -- "$repository"

# One line per [[bin]]: "<name> <required-features or ->". A read loop, not mapfile: macOS ships
# bash 3.2.
programs=()
while IFS= read -r entry; do
  programs+=("$entry")
done < <(awk '
  function emit() {
    if (name != "") print name, (features == "" ? "-" : features)
    name = ""
    features = ""
  }
  /^\[\[bin\]\]$/ { emit(); inbin = 1; next }
  /^\[/ { emit(); inbin = 0; next }
  inbin && /^name[[:space:]]*=/ { gsub(/"/, ""); sub(/^.*=[[:space:]]*/, ""); name = $0 }
  inbin && /^required-features[[:space:]]*=/ {
    gsub(/[]["[:space:]]/, "")
    sub(/^.*=/, "")
    features = $0
  }
  END { emit() }
' "$manifest")
if (( ${#programs[@]} == 0 )); then
  fail "no programs found in $manifest"
fi

features=()
if (( cuda )); then
  features=(--features cuda)
fi

step "build ${#programs[@]} programs (release)"
cargo build --locked --release -p train-station-examples --bins ${features[@]+"${features[@]}"}

passed=()
failed=()
skipped=()

step "run the programs (outputs under $output)"
for entry in "${programs[@]}"; do
  name=${entry%% *}
  required=${entry#* }
  if [[ $required != - ]] && (( ! cuda )); then
    skipped+=("$name (needs --cuda)")
    continue
  fi
  step "run $name"
  start=$(date +%s)
  status=0
  "$repository/target/release/$name" --output "$output/$name" || status=$?
  elapsed=$(( $(date +%s) - start ))
  if (( status == 0 )); then
    passed+=("$name (${elapsed}s)")
  else
    failed+=("$name (exit $status, ${elapsed}s)")
  fi
done

step "passed (${#passed[@]}): ${passed[*]:-none}"
if (( ${#skipped[@]} > 0 )); then
  step "skipped (${#skipped[@]}): ${skipped[*]}"
fi
if (( ${#failed[@]} > 0 )); then
  step "failed (${#failed[@]}):"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi
step "PASS"
