#!/bin/bash
# Prepare CHANGELOG.md for a release.
#
# Usage: scripts/prepare-release.sh
#
# Run on the release branch after bumping `version` in [workspace.package] of the root Cargo.toml.
# Adds a `## [X.Y.Z] - DATE` section below `## [Unreleased]` with the hand-written [Unreleased]
# notes and one entry per Conventional Commit on the branch (origin/master..HEAD), then resets
# [Unreleased] to its empty template. Only CHANGELOG.md changes and nothing is committed.
#
# Additive and recoverable: released sections are never rewritten. The script refuses to start
# when CHANGELOG.md has uncommitted changes, has no `## [Unreleased]` heading or already has a
# section for the version. It builds the new file beside CHANGELOG.md and replaces the original
# only after checking that everything outside [Unreleased] is byte-identical and that every
# hand-written [Unreleased] line is in the new section. Undo a run with
# `git checkout -- CHANGELOG.md`.
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repository"

changelog=CHANGELOG.md

usage() {
  cat <<'USAGE'
Usage: scripts/prepare-release.sh

Run on the release branch after bumping the version in [workspace.package] of Cargo.toml.
Adds the version's section to CHANGELOG.md from the notes under [Unreleased] and the
Conventional Commits on the branch, then resets [Unreleased]. Released sections are left
byte-identical and nothing is committed; undo with `git checkout -- CHANGELOG.md`.
USAGE
}

fail() {
  printf 'prepare-release: %s\n' "$*" >&2
  exit 1
}

case ${1:-} in
  "") ;;
  -h | --help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

# --- Version ------------------------------------------------------------------------------------

if [[ $(git branch --show-current) == master ]]; then
  fail "run this on the release branch, not on master"
fi
git fetch --quiet origin master || fail "cannot fetch origin/master"

workspace_version() {
  sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"$/\1/p'
}
version=$(workspace_version < Cargo.toml)
released=$(git show origin/master:Cargo.toml | workspace_version)

semantic_version='^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$'
if [[ ! $version =~ $semantic_version ]]; then
  fail "the [workspace.package] version '$version' in Cargo.toml is not X.Y.Z or X.Y.Z-PRERELEASE"
fi
if [[ $version == "$released" ]]; then
  fail "the version is still $released, as on master; bump it in [workspace.package] of Cargo.toml"
fi
lowest=$(printf '%s\n%s\n' "${version%%-*}" "${released%%-*}" |
  sort -t. -k1,1n -k2,2n -k3,3n | head -n 1)
if [[ ${version%%-*} != "${released%%-*}" && $lowest == "${version%%-*}" ]]; then
  fail "version $version is older than $released on master"
fi
# CI builds with --locked, so the lock file must already carry the new version.
locked=$(awk '$0 == "name = \"train-station\"" { getline; print; exit }' Cargo.lock)
if [[ $locked != "version = \"$version\"" ]]; then
  fail "Cargo.lock does not list train-station $version; refresh it with" \
    "\`cargo update --workspace\`"
fi

# --- Safe start ---------------------------------------------------------------------------------

[[ -f $changelog ]] || fail "$changelog not found"
if [[ -n $(git status --porcelain -- "$changelog") ]]; then
  fail "$changelog has uncommitted changes; commit or restore them first, so that" \
    "\`git checkout -- $changelog\` undoes exactly this run"
fi
if grep -q $'\r' "$changelog"; then
  fail "$changelog has CRLF line endings; convert it to LF first"
fi
unreleased_line=$(awk '$0 == "## [Unreleased]" { print NR }' "$changelog")
if [[ ! $unreleased_line =~ ^[0-9]+$ ]]; then
  fail "$changelog needs exactly one \`## [Unreleased]\` heading"
fi
if awk -v heading="## [$version]" 'index($0, heading) == 1 { found = 1 } END { exit !found }' \
  "$changelog"; then
  fail "$changelog already has a section for $version; edit it by hand, or delete it to" \
    "generate it again"
fi
# Everything from the first released section to the end of the file is copied byte for byte.
total_lines=$(awk 'END { print NR }' "$changelog")
first_release=$(awk -v after="$unreleased_line" 'NR > after && /^## / { print NR; exit }' \
  "$changelog")
first_release=${first_release:-$((total_lines + 1))}

work=""
candidate=""
trap 'rm -rf "$work" "$candidate"' EXIT
work=$(mktemp -d "${TMPDIR:-/tmp}/prepare-release.XXXXXX")

# --- Entries from the commits on the branch -----------------------------------------------------

section_for() {
  case $1 in
    feat) echo "Added" ;;
    fix) echo "Fixed" ;;
    perf) echo "Performance" ;;
    docs) echo "Documentation" ;;
    chore) echo "Maintenance" ;;
    *) echo "Other changes" ;;
  esac
}

capitalize() {
  printf '%s%s\n' "$(printf '%s' "${1:0:1}" | tr '[:lower:]' '[:upper:]')" "${1:1}"
}

# One indented bullet per list item or paragraph of a commit body: wrapped lines are joined, and
# `Name-by:` trailers (Co-Authored-By, Signed-off-by) and the BREAKING CHANGE footer are left out.
# So are pull request template leftovers in a squash message: headings, HTML comments and
# checklist items (`- [ ]`, `- [x]`).
body_bullets() {
  awk '
    function emit() { if (item != "") print "    - " item; item = "" }
    { sub(/\r$/, "") }
    comment { if (index($0, "-->")) comment = 0; next }
    /^[ \t]*<!--/ { emit(); if (!index($0, "-->")) comment = 1; next }
    /^#+[ \t]/ { emit(); next }
    /^[ \t]*[-*][ \t]+\[[ xX]\]/ { emit(); next }
    /^BREAKING[ -]CHANGE:/ { emit(); breaking = 1; next }
    breaking && /^[A-Za-z][A-Za-z-]*: / { breaking = 0 }
    breaking { next }
    tolower($0) ~ /^[a-z-]+-by: / { next }
    !NF { emit(); next }
    /^[ \t]*[-*][ \t]+/ { emit(); sub(/^[ \t]*[-*][ \t]+/, ""); item = $0; next }
    { sub(/^[ \t]+/, ""); item = (item == "") ? $0 : item " " $0 }
    END { emit() }
  '
}

# The text of the BREAKING CHANGE footer on one line. It runs to the next footer or the end of
# the message, as Conventional Commits defines it.
breaking_text() {
  awk '
    { sub(/\r$/, "") }
    /^BREAKING[ -]CHANGE:/ {
      found = 1; sub(/^BREAKING[ -]CHANGE:[ \t]*/, "")
      text = (text == "") ? $0 : text " " $0; next
    }
    found && /^[A-Za-z][A-Za-z-]*: / { found = 0 }
    found && NF { sub(/^[ \t]+/, ""); text = (text == "") ? $0 : text " " $0 }
    END { print text }
  '
}

subject_pattern='^([a-z]+)(\([^)]*\))?(!)?:[[:space:]]*(.+)$'
release_pattern='^chore(\([^)]*\))?:[[:space:]]*release version '
commits=$(git rev-list --reverse --no-merges origin/master..HEAD)
for commit in $commits; do
  subject=$(git log -n 1 --format=%s "$commit")
  body=$(git log -n 1 --format=%b "$commit")
  # The release commit itself is not a change.
  if [[ $subject =~ $release_pattern ]]; then
    continue
  fi
  # The section heading names the type, so the entry drops the `type(scope)!:` prefix.
  if [[ $subject =~ $subject_pattern ]]; then
    type=${BASH_REMATCH[1]}
    breaking_mark=${BASH_REMATCH[3]}
    summary=${BASH_REMATCH[4]}
    section=$(section_for "$type")
  else
    breaking_mark=""
    summary=$subject
    section="Other changes"
  fi
  summary=$(capitalize "$summary")
  {
    printf -- '- %s\n' "$summary"
    printf '%s\n' "$body" | body_bullets
  } >> "$work/$section"
  # Breaking: `!` before the colon or a BREAKING CHANGE footer; the footer text is the entry.
  breaking=$(printf '%s\n' "$body" | breaking_text)
  if [[ -n $breaking_mark || -n $breaking ]]; then
    printf -- '- %s\n' "$(capitalize "${breaking:-$summary}")" >> "$work/Breaking changes"
  fi
done

for section in "Breaking changes" Added Fixed Performance Documentation Maintenance \
  "Other changes"; do
  if [[ -f $work/$section ]]; then
    printf '### %s\n' "$section"
    cat "$work/$section"
  fi
done > "$work/generated.md"

# --- The new section ----------------------------------------------------------------------------

awk -v first="$((unreleased_line + 1))" -v last="$((first_release - 1))" \
  'NR >= first && NR <= last' "$changelog" > "$work/unreleased.md"

# Hand-written lines are copied as written; empty `- ` placeholders and the sections left empty
# are dropped. Commit entries follow the hand-written ones under the same heading. Sections with
# the standard names are put in the standard order, breaking changes first; other hand-written
# sections stay above or below them, as written. Prose left under an otherwise empty template
# section closes the release section.
awk '
  function trim(text) {
    sub(/^([ \t]*\n)+/, "", text)
    sub(/\n([ \t]*\n)+$/, "\n", text)
    return text
  }
  function has_list(text,    lines, count, i) {
    count = split(text, lines, "\n")
    for (i = 1; i <= count; i++) if (lines[i] ~ /^[ \t]*([-*+]|[0-9]+[.)])[ \t]/) return 1
    return 0
  }
  function ends_in_list(text,    lines, count) {
    count = split(text, lines, "\n")
    return lines[count - 1] ~ /^([ \t]+|([-*+]|[0-9]+[.)])[ \t])/
  }
  function emit(heading,    notes, entries) {
    notes = trim(written[heading]); entries = generated[heading]
    done[heading] = 1
    if (placeholder[heading] && notes != "" && !has_list(notes)) {
      closing = closing notes "\n"
      notes = ""
    }
    if (notes == "" && entries == "") return
    printf "%s\n\n%s", heading, notes
    if (notes != "" && entries != "" && !ends_in_list(notes)) printf "\n"
    printf "%s\n", entries
  }
  BEGIN {
    list = "Breaking changes,Added,Changed,Deprecated,Removed,Fixed,Performance,Security"
    count = split(list ",Documentation,Maintenance,Other changes", names, ",")
    for (i = 1; i <= count; i++) { standard[i] = "### " names[i]; is_standard[standard[i]] = 1 }
  }
  FILENAME == ARGV[1] && /^### / {
    current = $0
    if (!(current in written)) {
      order[++sections] = current; written[current] = ""
      above[current] = !standard_seen
    }
    if (current in is_standard) standard_seen = 1
    next
  }
  FILENAME == ARGV[1] && /^[ \t]*-[ \t]*$/ { placeholder[current] = 1; next }
  FILENAME == ARGV[1] && current == "" { preamble = preamble $0 "\n"; next }
  FILENAME == ARGV[1] { written[current] = written[current] $0 "\n"; next }
  /^### / { current = $0; next }
  { generated[current] = generated[current] $0 "\n" }
  END {
    preamble = trim(preamble)
    if (preamble != "") printf "%s\n", preamble
    for (i = 1; i <= sections; i++)
      if (!(order[i] in is_standard) && above[order[i]]) emit(order[i])
    for (i = 1; i <= count; i++)
      if ((standard[i] in written) || (standard[i] in generated)) emit(standard[i])
    for (i = 1; i <= sections; i++) if (!(order[i] in done)) emit(order[i])
    printf "%s", closing
  }
' "$work/unreleased.md" "$work/generated.md" | awk '
  # One blank line between blocks and none at the end.
  NF { if (blank && printed) print ""; blank = 0; printed = 1; print; next }
  { blank = 1 }
' > "$work/release.md"

if [[ ! -s $work/release.md ]]; then
  fail "nothing to release: no notes under [Unreleased] and no commits on the branch besides the" \
    "release commit"
fi

# --- The new file -------------------------------------------------------------------------------

# A copy keeps the file mode; the candidate is beside the original so the final rename is atomic.
candidate=$(mktemp "$changelog.XXXXXX")
cp -p "$changelog" "$candidate"
{
  head -n "$unreleased_line" "$changelog"
  echo
  for section in Added Changed Fixed Performance "Breaking changes" Documentation Maintenance \
    Security; do
    printf '### %s\n- \n\n' "$section"
  done
  printf '## [%s] - %s\n\n' "$version" "$(date +%Y-%m-%d)"
  cat "$work/release.md"
  if ((first_release <= total_lines)); then
    echo
    tail -n +"$first_release" "$changelog"
  fi
} > "$candidate"

# --- Checks before the original is replaced -----------------------------------------------------

head -n "$unreleased_line" "$changelog" > "$work/header.old"
head -n "$unreleased_line" "$candidate" > "$work/header.new"
tail -n +"$first_release" "$changelog" > "$work/history.old"
history_bytes=$(($(wc -c < "$work/history.old")))
if ((history_bytes > 0)); then
  tail -c "$history_bytes" "$candidate" > "$work/history.new"
else
  : > "$work/history.new"
fi
if ! cmp -s "$work/header.old" "$work/header.new" ||
  ! cmp -s "$work/history.old" "$work/history.new"; then
  fail "the lines outside [Unreleased] would not stay byte-identical; $changelog is unchanged"
fi

awk -v heading="## [$version]" '
  index($0, heading) == 1 { section = 1; next }
  section && /^## / { exit }
  section
' "$candidate" > "$work/section.new"
lost=$(awk '
  FILENAME == ARGV[1] {
    if (NF && $0 !~ /^### / && $0 !~ /^[ \t]*-[ \t]*$/) need[$0]++
    next
  }
  ($0 in need) && need[$0] > 0 { need[$0]-- }
  END { for (line in need) if (need[line] > 0) print "  " line }
' "$work/unreleased.md" "$work/section.new")
if [[ -n $lost ]]; then
  fail "these [Unreleased] lines would be missing from the $version section; $changelog is" \
    "unchanged:"$'\n'"$lost"
fi

mv -f "$candidate" "$changelog"

# --- Report -------------------------------------------------------------------------------------

cat <<REPORT
$changelog: added the $version section (master has $released) and reset [Unreleased].

## [$version] - $(date +%Y-%m-%d)

$(cat "$work/release.md")

$(git diff --stat -- "$changelog")

Undo with: git checkout -- $changelog

Next steps:
1. Review and edit the new section:
     git diff $changelog
2. Commit the release:
     git add Cargo.toml Cargo.lock $changelog
     git commit -m "chore: release version $version"
3. Push the branch, open a pull request with a Conventional Commit title, wait for CI and
   squash-merge it into master.
4. Tag the merge commit and push the tag; release.yml creates the GitHub release from the
   $version section:
     git checkout master
     git pull --ff-only origin master
     git tag -a v$version -m "Train Station $version"
     git push origin v$version
5. Publish to crates.io: run the Publish workflow (publish.yml) from master with tag v$version.
REPORT
