#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="$(pwd)"
TIMESTAMP="$(date '+%Y-%m-%d_%H-%M-%S')"

cd "$REPO_ROOT"

if command -v tar >/dev/null 2>&1; then
    OUTPUT="${OUT_DIR}/${TIMESTAMP}.tar"
    git archive --format=tar -o "$OUTPUT" HEAD
elif command -v zip >/dev/null 2>&1; then
    OUTPUT="${OUT_DIR}/${TIMESTAMP}.zip"
    git archive --format=zip -o "$OUTPUT" HEAD
else
    echo "Error: neither tar nor zip is available" >&2
    exit 1
fi

echo "Created: $OUTPUT"
