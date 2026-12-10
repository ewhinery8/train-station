#!/bin/bash
set -e

# Release preparation script for train-station
# Usage: ./scripts/prepare-release.sh
# 
# This script should be run from a feature branch before merging to master.
# It will prepare the changelog and provide commit/tag templates for release.

if [ $# -ne 0 ]; then
    echo "Usage: $0"
    echo ""
    echo "This script should be run from a feature branch before merging to master."
    echo "It will:"
    echo "1. Check that version has been updated compared to master"
    echo "2. Generate changelog entries from branch changes"
    echo "3. Update CHANGELOG.md with new version section"
    echo "4. Provide commit and tag templates for release"
    echo ""
    echo "Note: This script only modifies CHANGELOG.md and provides templates."
    echo "No git commands are executed automatically."
    exit 1
fi

echo "=== Train Station Release Preparation ==="
echo ""

# Get current branch
CURRENT_BRANCH=$(git branch --show-current)
if [ "$CURRENT_BRANCH" = "master" ]; then
    echo "Error: This script should be run from a feature branch, not master"
    echo "Current branch: $CURRENT_BRANCH"
    echo ""
    echo "Please run this from your feature branch before merging to master."
    exit 1
fi

echo "Current branch: $CURRENT_BRANCH"

# Fetch latest master to ensure we have up-to-date comparison
echo "Fetching latest master for comparison..."
git fetch origin master

# Get the workspace version ([workspace.package] in the root Cargo.toml) from both branches
workspace_version() {
    sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"$/\1/p'
}
CURRENT_VERSION=$(workspace_version < Cargo.toml)
MASTER_VERSION=$(git show origin/master:Cargo.toml | workspace_version)
if [ -z "$CURRENT_VERSION" ]; then
    echo "Error: no version in [workspace.package] of Cargo.toml"
    exit 1
fi

echo "Master version: $MASTER_VERSION"
echo "Current version: $CURRENT_VERSION"

# Check if version has been updated
if [ "$CURRENT_VERSION" = "$MASTER_VERSION" ]; then
    echo ""
    echo "Error: Version has not been updated compared to master"
    echo "Please update the version in [workspace.package] of Cargo.toml before running this script."
    echo ""
    echo "Current version in both branches: $CURRENT_VERSION"
    echo "Expected: A newer version than $MASTER_VERSION"
    exit 1
fi

echo ""
echo "Version has been updated: $MASTER_VERSION → $CURRENT_VERSION"

# Generate changelog entries from branch changes
echo ""
echo "=== Generating Changelog Entries ==="

# Get all commits from master to current branch (including staged changes)
COMMIT_RANGE="origin/master..HEAD"
echo "Analyzing changes from master to current branch..."

# Check if there are any commits to analyze
COMMIT_COUNT=$(git rev-list --count $COMMIT_RANGE 2>/dev/null || echo "0")
if [ "$COMMIT_COUNT" -eq 0 ]; then
    echo "Warning: No commits found between master and current branch"
    echo "This might indicate the branch is not ahead of master"
fi

# Create temporary changelog content
TEMP_CHANGELOG=$(mktemp)
echo "## [$CURRENT_VERSION] - $(date +%Y-%m-%d)" > "$TEMP_CHANGELOG"
echo "" >> "$TEMP_CHANGELOG"

# Parse conventional commits and categorize by full commit messages
# Get all commit hashes in reverse order (oldest first for proper changelog order)
COMMIT_HASHES=$(git rev-list --reverse $COMMIT_RANGE 2>/dev/null || true)

# Initialize sections
BREAKING_PATTERN='^[a-z]+(\([^)]*\))?!:'
FEAT_COMMITS=""
FIX_COMMITS=""
PERF_COMMITS=""
DOCS_COMMITS=""
CHORE_COMMITS=""
BREAKING_COMMITS=""
OTHER_COMMITS=""

# Process each commit individually to get full messages
if [ -n "$COMMIT_HASHES" ]; then
    for commit in $COMMIT_HASHES; do
        # Get the commit subject and body separately
        SUBJECT=$(git log --format="%s" -n 1 "$commit")
        RAW_BODY=$(git log --format="%b" -n 1 "$commit")

        # Strip conventional prefix from subject since section headers indicate the type
        STRIPPED_SUBJECT=$(echo "$SUBJECT" | sed -E 's/^[a-z]+(!)?(\([^)]*\))?:[[:space:]]*//')
        COMMIT_ENTRY="- $STRIPPED_SUBJECT"
        
        # Format body as indented bullet list (    - ...), stripping any existing list markers
        if [ -n "$RAW_BODY" ]; then
            # One bullet per list item or paragraph: wrapped lines are joined, and trailers
            # (Co-Authored-By, Signed-off-by) and the BREAKING CHANGE paragraph are left out.
            BODY_BULLETS=$(echo "$RAW_BODY" | sed 's/\r$//' | awk '
                function emit() { if (item != "") print "    - " item; item = "" }
                /^(Co-Authored-By|Signed-off-by):/ { next }
                /^BREAKING CHANGE:/ { emit(); skip = 1; next }
                !NF { emit(); skip = 0; next }
                skip { next }
                /^[[:space:]]*[-*][[:space:]]+/ {
                    emit(); sub(/^[[:space:]]*[-*][[:space:]]+/, ""); item = $0; next
                }
                { sub(/^[[:space:]]+/, ""); item = (item == "") ? $0 : item " " $0 }
                END { emit() }
            ')
            if [ -n "$BODY_BULLETS" ]; then
                COMMIT_ENTRY="$COMMIT_ENTRY"$'\n'"$BODY_BULLETS"
            fi
        fi
        
        # Check for breaking changes first (`!` before the colon: feat!:, fix(scope)!:)
        if [[ "$SUBJECT" =~ $BREAKING_PATTERN ]]; then
            if [ -n "$BREAKING_COMMITS" ]; then
                BREAKING_COMMITS="$BREAKING_COMMITS"$'\n\n'
            fi
            
            # For breaking changes, extract BREAKING CHANGE: content or use already-stripped subject
            BREAKING_ENTRY=""
            BREAKING_TEXT=$(echo "$RAW_BODY" | sed 's/\r$//' | awk '
                /^BREAKING CHANGE:/ { found = 1; sub(/^BREAKING CHANGE:[[:space:]]*/, "") }
                found && !NF { exit }
                found { sub(/^[[:space:]]+/, ""); text = (text == "") ? $0 : text " " $0 }
                END { print text }
            ')
            if [ -n "$BREAKING_TEXT" ]; then
                BREAKING_ENTRY="- $BREAKING_TEXT"
            else
                # Fallback to stripped subject (prefix already removed above)
                BREAKING_ENTRY="- $STRIPPED_SUBJECT"
            fi
            
            BREAKING_COMMITS="$BREAKING_COMMITS$BREAKING_ENTRY"
        fi
        
        # Categorize based on conventional commit type
        if [[ "$SUBJECT" =~ ^feat[^:]*: ]]; then
            if [ -n "$FEAT_COMMITS" ]; then
                FEAT_COMMITS="$FEAT_COMMITS"$'\n\n'
            fi
            FEAT_COMMITS="$FEAT_COMMITS$COMMIT_ENTRY"
        elif [[ "$SUBJECT" =~ ^fix[^:]*: ]]; then
            if [ -n "$FIX_COMMITS" ]; then
                FIX_COMMITS="$FIX_COMMITS"$'\n\n'
            fi
            FIX_COMMITS="$FIX_COMMITS$COMMIT_ENTRY"
        elif [[ "$SUBJECT" =~ ^perf[^:]*: ]]; then
            if [ -n "$PERF_COMMITS" ]; then
                PERF_COMMITS="$PERF_COMMITS"$'\n\n'
            fi
            PERF_COMMITS="$PERF_COMMITS$COMMIT_ENTRY"
        elif [[ "$SUBJECT" =~ ^docs[^:]*: ]]; then
            if [ -n "$DOCS_COMMITS" ]; then
                DOCS_COMMITS="$DOCS_COMMITS"$'\n\n'
            fi
            DOCS_COMMITS="$DOCS_COMMITS$COMMIT_ENTRY"
        elif [[ "$SUBJECT" =~ ^chore[^:]*: ]] && [[ ! "$SUBJECT" =~ ^chore(\([^\)]*\))?:[[:space:]]*release\ version ]]; then
            if [ -n "$CHORE_COMMITS" ]; then
                CHORE_COMMITS="$CHORE_COMMITS"$'\n\n'
            fi
            CHORE_COMMITS="$CHORE_COMMITS$COMMIT_ENTRY"
        else
            # Handle other commit types (refactor, test, style, etc.)
            if [ -n "$OTHER_COMMITS" ]; then
                OTHER_COMMITS="$OTHER_COMMITS"$'\n\n'
            fi
            OTHER_COMMITS="$OTHER_COMMITS$COMMIT_ENTRY"
        fi
    done
fi

# Add sections to changelog
echo "### Added" >> "$TEMP_CHANGELOG"
if [ -n "$FEAT_COMMITS" ]; then
    echo "$FEAT_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No new features" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

echo "### Fixed" >> "$TEMP_CHANGELOG"
if [ -n "$FIX_COMMITS" ]; then
    echo "$FIX_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No bug fixes" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

echo "### Performance" >> "$TEMP_CHANGELOG"
if [ -n "$PERF_COMMITS" ]; then
    echo "$PERF_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No performance improvements" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

echo "### Breaking Changes" >> "$TEMP_CHANGELOG"
if [ -n "$BREAKING_COMMITS" ]; then
    echo "$BREAKING_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No breaking changes" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

echo "### Documentation" >> "$TEMP_CHANGELOG"
if [ -n "$DOCS_COMMITS" ]; then
    echo "$DOCS_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No documentation changes" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

echo "### Maintenance" >> "$TEMP_CHANGELOG"
if [ -n "$CHORE_COMMITS" ]; then
    echo "$CHORE_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No maintenance changes" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

echo "### Other Changes" >> "$TEMP_CHANGELOG"
if [ -n "$OTHER_COMMITS" ]; then
    echo "$OTHER_COMMITS" >> "$TEMP_CHANGELOG"
else
    echo "- No other changes" >> "$TEMP_CHANGELOG"
fi
echo "" >> "$TEMP_CHANGELOG"

# Update CHANGELOG.md by inserting new version after [Unreleased]
echo ""
echo "=== Updating CHANGELOG.md ==="

if [ -f "CHANGELOG.md" ]; then
    echo "Updating CHANGELOG.md..."
    
    # Create temporary file for updated changelog
    UPDATED_CHANGELOG=$(mktemp)
    
    # Find where the Unreleased section starts and the first release begins
    UNRELEASED_END=$(grep -n "^## \[Unreleased\]" CHANGELOG.md | cut -d: -f1)
    FIRST_RELEASE=$(grep -n "^## \[[0-9]" CHANGELOG.md | head -1 | cut -d: -f1)
    if [ -z "$FIRST_RELEASE" ]; then
        FIRST_RELEASE=$(( $(wc -l < CHANGELOG.md) + 1 ))
    fi

    # Curated notes written under [Unreleased] move into the new version section. Template
    # sections whose only entries are empty "- " placeholders are dropped.
    CURATED_NOTES=$(mktemp)
    sed -n "$((UNRELEASED_END + 1)),$((FIRST_RELEASE - 1))p" CHANGELOG.md | awk '
        function flush() { if (has_entry) printf "%s", buffer; buffer = ""; has_entry = 0 }
        /^### / { flush(); buffer = $0 "\n"; in_section = 1; placeholder = 0; next }
        !in_section { print; next }
        /^[[:space:]]*-[[:space:]]*$/ { placeholder = 1; buffer = buffer $0 "\n"; next }
        placeholder && !has_entry && NF && $0 !~ /^[[:space:]]*-/ {
            buffer = ""; in_section = 0; placeholder = 0; print; next
        }
        { buffer = buffer $0 "\n"; if (NF) has_entry = 1 }
        END { flush() }
    ' | awk 'NF { started = 1 } started' > "$CURATED_NOTES"
    
    # Copy header and Unreleased section title
    sed -n "1,${UNRELEASED_END}p" CHANGELOG.md > "$UPDATED_CHANGELOG"
    
    # Add reset Unreleased section
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Added" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Changed" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Fixed" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Performance" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Breaking Changes" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Documentation" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Maintenance" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    echo "### Security" >> "$UPDATED_CHANGELOG"
    echo "- " >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    
    # Add the new version section: heading, curated notes, then the generated commit sections.
    # A generated section whose heading the curated notes already use (for example "### Added")
    # is appended to the curated one, and its "- No ..." placeholder is dropped.
    GENERATED_SECTIONS=$(mktemp)
    tail -n +3 "$TEMP_CHANGELOG" > "$GENERATED_SECTIONS"
    head -1 "$TEMP_CHANGELOG" >> "$UPDATED_CHANGELOG"
    echo "" >> "$UPDATED_CHANGELOG"
    awk '
        /^### / {
            current = $0
            if (!(current in body)) { order[++count] = current; body[current] = "" }
            else body[current] = body[current] "\n"
            next
        }
        current == "" { prose = prose $0 "\n"; next }
        generated && body[current] ~ /[^[:space:]]/ &&
            /^- No (new features|bug fixes|performance improvements|breaking changes|documentation changes|maintenance changes|other changes)$/ { next }
        { body[current] = body[current] $0 "\n" }
        END {
            printf "%s", prose
            for (i = 1; i <= count; i++) printf "%s\n%s\n", order[i], body[order[i]]
        }
    ' generated=0 "$CURATED_NOTES" generated=1 "$GENERATED_SECTIONS" >> "$UPDATED_CHANGELOG"
    rm "$CURATED_NOTES" "$GENERATED_SECTIONS"
    
    # Add all existing releases (preserve everything from first release onward)
    sed -n "${FIRST_RELEASE},\$p" CHANGELOG.md >> "$UPDATED_CHANGELOG"
    
    # Replace the original changelog
    mv "$UPDATED_CHANGELOG" "CHANGELOG.md"
    echo "CHANGELOG.md updated successfully"
else
    echo "Warning: CHANGELOG.md not found, creating new one..."
    cat > "CHANGELOG.md" << EOF
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- 

### Changed
- 

### Fixed
- 

### Performance
- 

### Breaking Changes
- 

### Documentation
- 

### Maintenance
- 

### Security
- 

EOF
    cat "$TEMP_CHANGELOG" >> "CHANGELOG.md"
    echo "CHANGELOG.md created with new version section"
fi

# Clean up temporary file
rm "$TEMP_CHANGELOG"

# Normalize CHANGELOG formatting (bullets/blank lines) recursively
echo "Normalizing CHANGELOG formatting..."
TMP_NORM=$(mktemp)
awk 'NF{blank=0} !NF{if(blank) next; blank=1} {print}' CHANGELOG.md > "$TMP_NORM"
mv "$TMP_NORM" CHANGELOG.md
sed -i -E \
  -e 's/^([[:space:]]*-)[[:space:]]+$/\1 /' \
  -e 's/^  - /    - /' \
  -e 's/^[[:space:]]+$/\n/' \
  CHANGELOG.md

# Show the generated changelog section
echo ""
echo "=== Generated Changelog Section ==="
sed -n "/^## \[$CURRENT_VERSION\]/,/^## \[/{ /^## \[/{ /$CURRENT_VERSION/p; /$CURRENT_VERSION/!q }; /^## \[/!p }" CHANGELOG.md

echo ""
echo "=== Release Preparation Complete! ==="
echo ""
echo "Changes made:"
echo "- Updated CHANGELOG.md with version $CURRENT_VERSION section (curated [Unreleased] notes plus commit entries)"
echo ""
echo "=== COMMIT TEMPLATE ==="
echo "Use this commit message for the final commit before merging to master:"
echo ""
echo "chore: release version $CURRENT_VERSION"
echo ""
echo "=== TAG TEMPLATE ==="
echo "Use this tag after merging to master:"
echo ""
echo "v$CURRENT_VERSION"
echo ""
echo "=== NEXT STEPS ==="
echo "1. Review the CHANGELOG.md changes:"
echo "   git diff CHANGELOG.md"
echo ""
echo "2. Commit the changelog (copy and paste):"
echo "   git add CHANGELOG.md"
echo "   git commit -m \"chore: release version $CURRENT_VERSION\""
echo ""
echo "3. Push the branch, open a pull request, wait for CI and squash-merge it into master"
echo ""
echo "4. Tag the merge commit and push the tag:"
echo "   git checkout master"
echo "   git pull origin master"
echo "   git tag v$CURRENT_VERSION"
echo "   git push origin v$CURRENT_VERSION"
echo ""
echo "5. release.yml creates the GitHub release from this CHANGELOG section"
echo ""
echo "6. Publish to crates.io with the manual Publish workflow (publish.yml) and tag v$CURRENT_VERSION"
echo ""
echo "IMPORTANT: This script only modified CHANGELOG.md."
echo "No other files were changed, and no git commands were executed."
echo ""
echo "Release preparation completed successfully!"
