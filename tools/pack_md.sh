#!/usr/bin/env bash

# Convert Markdown, DOCX, or ODT documents using pandoc.
#
# Examples:
#   convert.sh report.md report.html
#   convert.sh report.md report.docx
#   convert.sh report.md report.odt
#   convert.sh notes.docx notes.html
#
# For HTML output:
#   - embeds local images/resources into a single file
#
# For DOCX/ODT:
#   - embeds images normally within the document package

set -Eeuo pipefail

die() {
    echo "ERROR: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage:
    convert.sh INPUT OUTPUT

Examples:
    convert.sh report.md report.html
    convert.sh report.md report.docx
    convert.sh report.md report.odt
EOF
}

[[ $# -eq 2 ]] || {
    usage
    exit 1
}

command -v pandoc >/dev/null 2>&1 \
    || die "pandoc not found in PATH"

input_file=$(realpath "$1")
output_file=$(realpath "$2")

[[ -f "$input_file" ]] \
    || die "Input file does not exist: $input_file"

input_dir=$(dirname "$input_file")

output_ext="${output_file##*.}"
output_ext=$(printf '%s' "$output_ext" | tr '[:upper:]' '[:lower:]')

case "$output_ext" in

    html|htm)
        pandoc \
            "$input_file" \
            --standalone \
            --embed-resources \
            --resource-path="$input_dir" \
            --resource-path="$(dirname "$input_file")" \
            -o "$output_file"
        ;;

    docx)
        pandoc \
            "$input_file" \
            --resource-path="$input_dir" \
            -o "$output_file"
        ;;

    odt)
        pandoc \
            "$input_file" \
            --resource-path="$input_dir" \
            -o "$output_file"
        ;;

    *)
        die "Unsupported output format: .$output_ext"
        ;;
esac

echo "Created: $output_file"