#!/usr/bin/env bash
set -euo pipefail

# Extensions to include (without leading dot)
INCLUDE_EXTENSIONS=(
    md
    py
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="$(pwd)"
TIMESTAMP="$(date '+%Y-%m-%d_%H-%M-%S')"

cd "$REPO_ROOT"

# Build git pathspecs:
#   :(glob)**/*.md
#   :(glob)**/*.py
PATHSPECS=()
for ext in "${INCLUDE_EXTENSIONS[@]}"; do
    PATHSPECS+=(":(glob)**/*.${ext}")
done

TMPFILE="$(mktemp)"
trap 'rm -f "$TMPFILE"' EXIT

git ls-files -z -- "${PATHSPECS[@]}" > "$TMPFILE"

if command -v tar >/dev/null 2>&1; then
    OUTPUT="${OUT_DIR}/${TIMESTAMP}.tar"
    tar --null -T "$TMPFILE" -cf "$OUTPUT"

elif command -v zip >/dev/null 2>&1; then
    OUTPUT="${OUT_DIR}/${TIMESTAMP}.zip"

    tr '\0' '\n' < "$TMPFILE" | zip -q "$OUTPUT" -@

else
    echo "Error: neither tar nor zip is available" >&2
    exit 1
fi

echo "Created: $OUTPUT"
