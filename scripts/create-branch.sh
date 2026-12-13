#!/bin/bash
# Create a `<type>/<description>` branch from an up-to-date master ("Branches" in CONTRIBUTING.md).
#
# Usage: scripts/create-branch.sh <type> <description>
# Example: scripts/create-branch.sh feat tensor-broadcasting
#
# Types: feat, fix, perf, docs, refactor, test, chore.
#
# Needs a clean working tree on master. Fetches origin, fast-forwards the local master and
# switches to the new branch. Nothing is pushed.
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repository"

usage() {
  cat <<'USAGE'
Usage: scripts/create-branch.sh <type> <description>

Creates the branch <type>/<description> from an up-to-date master and switches to it. Needs a
clean working tree on master. Nothing is pushed.

  type         feat, fix, perf, docs, refactor, test or chore
  description  lowercase words and digits joined by hyphens

Example:
  scripts/create-branch.sh feat tensor-broadcasting
USAGE
}

fail() {
  printf 'create-branch: %s\n' "$*" >&2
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
  feat | fix | perf | docs | refactor | test | chore) ;;
  *) fail "unknown type '$1'; use feat, fix, perf, docs, refactor, test or chore" ;;
esac
if [[ ! $2 =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]]; then
  fail "invalid description '$2'; use lowercase words and digits joined by hyphens"
fi
branch="$1/$2"

if [[ -n $(git status --porcelain) ]]; then
  git status --short >&2
  fail "the working tree is not clean; commit or stash the changes above first"
fi
current=$(git branch --show-current)
if [[ $current != master ]]; then
  fail "on '$current'; switch to master first (git checkout master)"
fi
if git show-ref --verify --quiet "refs/heads/$branch"; then
  fail "branch '$branch' already exists locally"
fi

git fetch origin master
# Exit status 2 means origin has no such branch; any other failure is a real one.
remote_status=0
git ls-remote --exit-code --heads origin "refs/heads/$branch" >/dev/null || remote_status=$?
case $remote_status in
  0) fail "branch '$branch' already exists on origin; fetch it and check it out instead" ;;
  2) ;;
  *) fail "cannot list the branches of origin" ;;
esac
git merge --ff-only origin/master
git checkout -b "$branch"

echo "create-branch: created '$branch' from master"
echo "Commit with a conventional commit message ($1: <description>), then push:"
echo "  git push -u origin $branch"
