#!/bin/bash
# Add a hand-written entry under `## [Unreleased]` in CHANGELOG.md.
#
# Usage: scripts/add-changelog-entry.sh <type> <description>
# Example: scripts/add-changelog-entry.sh fixed "Gradient of slice views with a negative step"
#
# Types: added, changed, fixed, performance, security, breaking, docs, maintenance.
#
# The entry becomes the first item of its `### <Section>` list, replacing the empty `- `
# placeholder when it is still there. scripts/prepare-release.sh moves the entries into the
# release section.
#
# Only that list changes: the script builds the new file beside CHANGELOG.md, checks that every
# other line is byte-identical and only then replaces the original. Nothing is committed; review
# with `git diff CHANGELOG.md`.
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repository"

changelog=CHANGELOG.md

usage() {
  cat <<'USAGE'
Usage: scripts/add-changelog-entry.sh <type> <description>

Adds "- <description>" to a section under [Unreleased] in CHANGELOG.md. Nothing else in the
file changes and nothing is committed.

Types:
  added        New features
  changed      Changes to existing behaviour
  fixed        Bug fixes
  performance  Performance improvements
  security     Security fixes
  breaking     Breaking changes and how to migrate
  docs         Documentation changes
  maintenance  Build, CI and tooling changes

Examples:
  scripts/add-changelog-entry.sh added "Tensor broadcasting for arbitrary shapes"
  scripts/add-changelog-entry.sh fixed "Memory leak in gradient accumulation"
  scripts/add-changelog-entry.sh breaking "narrow takes a length; pass end - start"
USAGE
}

fail() {
  printf 'add-changelog-entry: %s\n' "$*" >&2
  exit 1
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  usage
  exit 0
fi
if [[ $# -ne 2 ]]; then
  usage >&2
  exit 2
fi

case $1 in
  added) section="Added" ;;
  changed) section="Changed" ;;
  fixed) section="Fixed" ;;
  performance) section="Performance" ;;
  security) section="Security" ;;
  breaking) section="Breaking changes" ;;
  docs) section="Documentation" ;;
  maintenance) section="Maintenance" ;;
  *)
    fail "unknown type '$1'; use added, changed, fixed, performance, security, breaking, docs" \
      "or maintenance"
    ;;
esac
description=$2
if [[ -z ${description//[[:space:]]/} ]]; then
  fail "the description is empty"
fi
if [[ $description == *$'\n'* ]]; then
  fail "the description must be one line"
fi
export ENTRY="- $description"

# --- Locate the section -------------------------------------------------------------------------

[[ -f $changelog ]] || fail "$changelog not found"
if grep -q $'\r' "$changelog"; then
  fail "$changelog has CRLF line endings; convert it to LF first"
fi
unreleased_line=$(awk '$0 == "## [Unreleased]" { print NR }' "$changelog")
if [[ ! $unreleased_line =~ ^[0-9]+$ ]]; then
  fail "$changelog needs exactly one \`## [Unreleased]\` heading"
fi
section_line=$(awk -v after="$unreleased_line" -v heading="### $section" '
  NR <= after { next }
  /^## / { exit }
  $0 == heading { print NR; exit }
' "$changelog")
if [[ -z $section_line ]]; then
  fail "no \`### $section\` section under \`## [Unreleased]\` in $changelog"
fi
section_end=$(awk -v after="$section_line" '
  NR > after && /^###? / { print NR - 1; found = 1; exit }
  END { if (!found) print NR }
' "$changelog")

work=""
candidate=""
trap 'rm -rf "$work" "$candidate"' EXIT
work=$(mktemp -d "${TMPDIR:-/tmp}/add-changelog-entry.XXXXXX")

# --- The new file -------------------------------------------------------------------------------

awk -v first="$section_line" -v last="$section_end" 'NR >= first && NR <= last' "$changelog" \
  > "$work/section.old"
# The entry replaces the first empty placeholder, or goes above the first entry, or directly
# below the heading of a section with no list.
awk '
  { line[NR] = $0 }
  END {
    for (i = 2; i <= NR && !target; i++) {
      if (line[i] ~ /^[ \t]*-[ \t]*$/) { target = i; replace = 1 }
      else if (line[i] ~ /^[-*] /) target = i
    }
    if (!target) target = 2
    for (i = 1; i <= NR; i++) {
      if (i == target) { print ENVIRON["ENTRY"]; if (replace) continue }
      print line[i]
    }
    if (target > NR) print ENVIRON["ENTRY"]
  }
' "$work/section.old" > "$work/section.new"

# A copy keeps the file mode; the candidate is beside the original so the final rename is atomic.
candidate=$(mktemp "$changelog.XXXXXX")
cp -p "$changelog" "$candidate"
{
  head -n "$((section_line - 1))" "$changelog"
  cat "$work/section.new"
  tail -n +"$((section_end + 1))" "$changelog"
} > "$candidate"

# --- Checks before the original is replaced -----------------------------------------------------

head -n "$((section_line - 1))" "$candidate" > "$work/above.new"
head -n "$((section_line - 1))" "$changelog" > "$work/above.old"
tail -n +"$((section_end + 1))" "$changelog" > "$work/below.old"
below_bytes=$(($(wc -c < "$work/below.old")))
if ((below_bytes > 0)); then
  tail -c "$below_bytes" "$candidate" > "$work/below.new"
else
  : > "$work/below.new"
fi
# Inside the section, the old lines must all remain, in order, around the one new entry.
awk '!/^[ \t]*-[ \t]*$/' "$work/section.old" > "$work/kept.old"
candidate_lines=$(awk 'END { print NR }' "$candidate")
below_lines=$(awk 'END { print NR }' "$work/below.old")
awk -v first="$section_line" -v last="$((candidate_lines - below_lines))" '
  NR < first || NR > last || /^[ \t]*-[ \t]*$/ { next }
  !seen && $0 == ENVIRON["ENTRY"] { seen = 1; next }
  { print }
' "$candidate" > "$work/kept.new"
if ! cmp -s "$work/above.old" "$work/above.new" ||
  ! cmp -s "$work/below.old" "$work/below.new" ||
  ! cmp -s "$work/kept.old" "$work/kept.new"; then
  fail "lines outside the new entry would change; $changelog is unchanged"
fi

mv -f "$candidate" "$changelog"

cat <<REPORT
$changelog: added under [Unreleased]

### $section
$ENTRY

Commit $changelog together with the change it describes. Review with: git diff $changelog
REPORT
