#!/usr/bin/env bash
# Apply a Git-style unified diff one file at a time. Leave unsuccessful
# file sections in <input>_leftover.diff; never edit the input patch.
set -euo pipefail

usage() { echo "Usage: bash patch_diff.sh /path/to/patch.diff" >&2; exit 64; }
[[ $# -eq 1 && -f $1 ]] || usage
command -v git >/dev/null || { echo 'git is required' >&2; exit 69; }
command -v awk >/dev/null || { echo 'awk is required' >&2; exit 69; }
git rev-parse --show-toplevel >/dev/null 2>&1 || {
  echo 'Run this inside a Git working tree.' >&2; exit 69;
}

# Resolve input before changing directories. Work from the repo root.
patch_dir=$(cd -- "$(dirname -- "$1")" && pwd -P)
patch_file="$patch_dir/$(basename -- "$1")"
name=$(basename -- "$patch_file")
if [[ $name == *.diff ]]; then
  leftover="$patch_dir/${name%.diff}_leftover.diff"
else
  leftover="$patch_dir/${name}_leftover.diff"
fi

root=$(git rev-parse --show-toplevel)
cd -- "$root"
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/patch_diff.XXXXXXXX")
tmpout=''
cleanup() {
  [[ -z $tmpout ]] || rm -f -- "$tmpout"
  rm -rf -- "$tmpdir"
}
trap cleanup EXIT

# Reserve a writable output BEFORE changing any repository files.
tmpout=$(mktemp "${leftover}.tmp.XXXXXXXX") || {
  echo "Cannot write leftover beside: $patch_file" >&2; exit 73;
}

# A standard 'git diff' has exactly one 'diff --git' header per file.
# All lines following a header belong to it until the next header.
# Reject input with leading unrelated text instead of silently dropping it.
if ! awk -v dir="$tmpdir" '
  /^diff --git / {
    if (out != "") close(out)
    count++
    out = sprintf("%s/%06d.diff", dir, count)
  }
  {
    if (out == "") {
      # Ignore empty preamble lines only; any other text is unsupported.
      if ($0 !~ /^[[:space:]]*$/) bad = 1
      next
    }
    print > out
  }
  END { if (count == 0 || bad) exit 1 }
' "$patch_file"; then
  cp -- "$patch_file" "$tmpout"
  mv -f -- "$tmpout" "$leftover"
  tmpout=''
  echo "Unsupported or malformed Git diff. Unchanged patch saved: $leftover" >&2
  exit 2
fi

ok=0
failed=0
# Decimal sequence filenames sort in file order, even with spaced paths.
for part in "$tmpdir"/*.diff; do
  # Header only for diagnostics; do not parse or execute quoted filenames.
  IFS= read -r header < "$part" || true
  applied=false

  # Try conservative parsing first, then whitespace drift, then EOF recovery.
  # EOF recovery is last because it can affect final-newline handling.
  for mode in strict tolerant eof_fallback; do
    if [[ $mode == strict ]]; then
      opts=(--recount)
    elif [[ $mode == tolerant ]]; then
      opts=(--recount --ignore-whitespace --whitespace=fix)
    else
      # Last resort only: this Git option may also alter final newlines.
      opts=(--recount --ignore-whitespace --inaccurate-eof --whitespace=fix)
    fi
    if git apply --check "${opts[@]}" "$part" >/dev/null 2>&1; then
      if git apply "${opts[@]}" "$part" >/dev/null 2>&1; then
        applied=true
        if [[ $mode == eof_fallback ]]; then
          printf "WARNING: EOF fallback used; inspect final newline: %s\n" "$header" >&2
        fi
        break
      fi
    fi
  done

  if [[ $applied == true ]]; then
    printf 'OK: %s\n' "$header"
    ((ok+=1))
  else
    printf 'LEFTOVER: %s\n' "$header" >&2
    cat -- "$part" >> "$tmpout"
    ((failed+=1))
  fi
done

if ((failed > 0)); then
  mv -f -- "$tmpout" "$leftover"
  tmpout=''
  printf 'Applied %d file section(s); %d failed. Remaining patch: %s\n' \
    "$ok" "$failed" "$leftover" >&2
  exit 2
fi

# Remove an old leftover only after everything has succeeded.
rm -f -- "$leftover"
printf 'Applied all %d file section(s); no leftovers.\n' "$ok"
