#!/usr/bin/env bash

set -euo pipefail

PATTERN="${1:-day1_experiments_*}"
SEARCH_ROOT="${2:-.}"
OUTPUT_ZIP="${3:-collected_logs.zip}"

tmpfile=$(mktemp)

# Find matching directories
find "$SEARCH_ROOT" -type d -name "$PATTERN" | while read -r dir; do
    # Find target files inside each matching directory
    find "$dir" -type f \
        \( \
            -name "*.txt" -o \
            -name "*.json" -o \
            -name "*.yaml" -o \
            -name "*.yml" -o \
            -name "*.log" \
        \)
done > "$tmpfile"

if [[ ! -s "$tmpfile" ]]; then
    echo "No matching files found."
    rm -f "$tmpfile"
    exit 1
fi

# Create zip while preserving relative paths
zip -@ "$OUTPUT_ZIP" < "$tmpfile"

rm -f "$tmpfile"

echo "Created: $OUTPUT_ZIP"
