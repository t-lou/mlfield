#!/bin/bash

SOURCE="$1"
TARGET="$2"

# Validate arguments
if [[ -z "$SOURCE" || -z "$TARGET" ]]; then
    echo "Usage: $0 <source_folder> <target_folder>"
    exit 1
fi

SOURCE="${SOURCE%/}"
TARGET="${TARGET%/}"

# Copy files individually
while IFS= read -r -d '' file; do
    # Get relative path
    relative="${file#"$SOURCE"/}"

    # Determine destination
    destination="$TARGET/$relative"

    # Create destination subfolder if missing
    mkdir -p "$(dirname "$destination")"

    # Copy individual file
    cp -p "$file" "$destination"

    echo "Copied: $relative"

done < <(find "$SOURCE" -type f -print0)
