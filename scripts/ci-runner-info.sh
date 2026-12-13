#!/bin/bash
# Print the runner's toolchain, CPU and resources, so a failing job can be matched to its hardware.
# The core tests exercise every SIMD tier the CPU reports (scalar, SSE2, AVX2, AVX-512 on x86-64).
#
# Usage: scripts/ci-runner-info.sh
#
# No `set -e`: a tool missing from one runner image leaves a gap in the report, not a failed job.
set -uo pipefail

echo "Runner: ${RUNNER_OS:-unknown} ${RUNNER_ARCH:-unknown}"
rustc --version --verbose
cargo --version

case "${RUNNER_OS:-$(uname -s)}" in
  Linux)
    lscpu | grep -E '^(Architecture|Model name|CPU\(s\)|Thread|Core)'
    simd=$(grep -o -w -E 'sse2|avx2|fma|avx512f|asimd' /proc/cpuinfo | sort -u | tr '\n' ' ')
    echo "SIMD: $simd"
    free -h | head -2
    ;;
  macOS | Darwin)
    sysctl -n machdep.cpu.brand_string
    echo "CPUs: $(sysctl -n hw.ncpu), memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"
    ;;
  Windows | MINGW* | MSYS*)
    powershell -NoProfile -Command \
      "Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors"
    ;;
esac
df -h . | tail -1
