#!/usr/bin/env bash

set -euo pipefail

OUTPUT="${1:-local_changes.md}"
OUTPUT_DISPLAY="$OUTPUT"
OUTPUT_DIR=$(cd "$(dirname "$OUTPUT")" && pwd -P)
OUTPUT="$OUTPUT_DIR/$(basename "$OUTPUT")"

REPO_ROOT=$(cd "$(git rev-parse --show-toplevel)" && pwd -P)
cd "$REPO_ROOT"

TMPDIR=$(mktemp -d)

cleanup() {
    rm -rf "$TMPDIR"
}
trap cleanup EXIT

# Collect status
git status --porcelain > "$TMPDIR/status.txt"

modified_count=0
new_count=0
deleted_count=0
binary_count=0

is_text_file() {
    local file="$1"

    if [ ! -f "$file" ]; then
        return 1
    fi

    if grep -Iq . "$file"; then
        return 0
    fi

    return 1
}

declare -a modified_files
declare -a new_files
declare -a deleted_files
declare -a binary_files

while IFS= read -r line; do
    status="${line:0:2}"
    file="${line:3}"

    if [ "$REPO_ROOT/$file" = "$OUTPUT" ]; then
        continue
    fi

    case "$status" in
        "??")
            if is_text_file "$file"; then
                new_files+=("$file")
                ((new_count+=1))
            else
                binary_files+=("NEW:$file")
                ((binary_count+=1))
            fi
            ;;
        *D|D*)
            deleted_files+=("$file")
            ((deleted_count+=1))
            ;;
        *)
            if is_text_file "$file"; then
                modified_files+=("$file")
                ((modified_count+=1))
            else
                binary_files+=("MODIFIED:$file")
                ((binary_count+=1))
            fi
            ;;
    esac
done < "$TMPDIR/status.txt"

echo "# Repository Local Changes" > "$OUTPUT"
echo "" >> "$OUTPUT"

cat >> "$OUTPUT" <<EOF
## Summary

- Modified files: $modified_count
- New files: $new_count
- Deleted files: $deleted_count
- Binary changes: $binary_count

---
EOF

echo "" >> "$OUTPUT"

echo "## Deleted Files" >> "$OUTPUT"
echo "" >> "$OUTPUT"

if [ "$deleted_count" -eq 0 ]; then
    echo "_None_" >> "$OUTPUT"
else
    for f in "${deleted_files[@]}"; do
        echo "- $f" >> "$OUTPUT"
    done
fi

echo "" >> "$OUTPUT"
echo "---" >> "$OUTPUT"
echo "" >> "$OUTPUT"

echo "## Binary Changes" >> "$OUTPUT"
echo "" >> "$OUTPUT"

if [ "$binary_count" -eq 0 ]; then
    echo "_None_" >> "$OUTPUT"
else
    for item in "${binary_files[@]}"; do
        status="${item%%:*}"
        file="${item#*:}"
        echo "- $status: $file" >> "$OUTPUT"
    done
fi

echo "" >> "$OUTPUT"
echo "---" >> "$OUTPUT"
echo "" >> "$OUTPUT"

echo "## Modified Files" >> "$OUTPUT"
echo "" >> "$OUTPUT"

if [ "$modified_count" -gt 0 ]; then
    for file in "${modified_files[@]}"; do
        echo "### $file" >> "$OUTPUT"
        echo "" >> "$OUTPUT"
        echo '```diff' >> "$OUTPUT"

        git diff -- "$file" >> "$OUTPUT"

        echo '```' >> "$OUTPUT"
        echo "" >> "$OUTPUT"
    done
fi

echo "---" >> "$OUTPUT"
echo "" >> "$OUTPUT"

echo "## New Files" >> "$OUTPUT"
echo "" >> "$OUTPUT"

if [ "$new_count" -gt 0 ]; then
    for file in "${new_files[@]}"; do
        echo "### $file" >> "$OUTPUT"
        echo "" >> "$OUTPUT"
        echo '```text' >> "$OUTPUT"

        cat "$file" >> "$OUTPUT"

        echo "" >> "$OUTPUT"
        echo '```' >> "$OUTPUT"
        echo "" >> "$OUTPUT"
    done
fi

echo "Written to: $OUTPUT_DISPLAY"
