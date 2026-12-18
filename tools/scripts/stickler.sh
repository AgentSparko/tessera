#!/usr/bin/env bash
# Runs the stickler release that lint.toml names, with the given arguments.
# The first run downloads it to ~/.cache/tessera/stickler and checks its hash.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
key() {
    sed -n "s/^stickler\.$1 = \"\(.*\)\"$/\1/p" "$root/lint.toml"
}
version=$(key version)
releases=$(key releases)
[ -n "$version" ] && [ -n "$releases" ] || {
    echo "stickler.sh: lint.toml needs stickler.version and stickler.releases" >&2
    exit 2
}

case "$(uname -s)-$(uname -m)" in
Linux-x86_64) platform=linux-x64 ;;
Linux-aarch64) platform=linux-arm64 ;;
Darwin-arm64) platform=darwin-arm64 ;;
*)
    echo "stickler.sh: no stickler release for $(uname -s) $(uname -m)" >&2
    exit 2
    ;;
esac

fetch() {
    local max=$1 out=$2 url=$3 attempt status code pause=2
    for attempt in 1 2 3 4 5; do
        status=0
        code=$(curl -fsSL --max-time "$max" -o "$out" -w '%{http_code}' "$url") || status=$?
        [ "$status" -eq 0 ] && return 0
        case "$status:$code" in
        22:408 | 22:429 | 22:5?? | 22:618 | 6:* | 7:* | 28:* | 35:* | 52:* | 56:*) ;;
        *) return 2 ;;
        esac
        [ "$attempt" -lt 5 ] || return 2
        echo "stickler.sh: $url failed (curl $status, HTTP $code), retrying in ${pause}s" >&2
        sleep "$pause"
        pause=$((pause * 2))
    done
}

dir="${XDG_CACHE_HOME:-$HOME/.cache}/tessera/stickler/$version"
bin="$dir/stickler"
if [ ! -x "$bin" ]; then
    part="$dir.part.$$"
    rm -rf "$part"
    mkdir -p "$part"
    trap 'rm -rf "$part"' EXIT
    zip="stickler-$platform.zip"
    base="$releases/v$version"
    fetch 300 "$part/$zip" "$base/$zip"
    fetch 60 "$part/SHA256SUMS" "$base/SHA256SUMS"
    if command -v sha256sum >/dev/null; then
        sum=(sha256sum)
    else
        sum=(shasum -a 256)
    fi
    want=$(awk -v z="$zip" '$2 == z { print $1 }' "$part/SHA256SUMS")
    got=$("${sum[@]}" "$part/$zip" | awk '{ print $1 }')
    [ -n "$want" ] && [ "$want" = "$got" ] || {
        echo "stickler.sh: $base/$zip does not match SHA256SUMS" >&2
        exit 2
    }
    unzip -q "$part/$zip" -d "$part"
    rm -f "$part/$zip"
    rm -rf "$dir"
    mv "$part" "$dir"
    trap - EXIT
fi

# lint also prints headroom for the crates its diff touches.
case "${1:-} ${2:-}" in
"lint comments" | "lint tables" | "lint --help") ;;
"lint "*)
    json='' base='' head='' staged=false
    args=("$@")
    for ((i = 1; i < ${#args[@]}; i++)); do
        case "${args[i]}" in
        --json) json=${args[i + 1]:-} ;;
        --base) base=${args[i + 1]:-} ;;
        --head) head=${args[i + 1]:-} ;;
        --staged) staged=true ;;
        esac
    done
    if [ -z "$json" ]; then
        json=$(mktemp)
        trap 'rm -f "$json"' EXIT
        set -- "$@" --json "$json"
    fi
    if [ -z "$base" ]; then
        for base in origin/main main HEAD; do
            git rev-parse -q --verify "$base^{commit}" >/dev/null && break
        done
    fi
    range=(--merge-base "$base" ${head:+"$head"})
    if $staged; then
        range=(--cached)
    fi
    status=0
    "$bin" "$@" || status=$?
    # CI also runs the comment style rules on the added lines.
    spacy="$HOME/.cache/tessera/check/spacy"
    [ -d "$spacy" ] || "$bin" style fetch "$spacy"
    if $staged; then
        "$bin" style staged "$spacy" || status=$?
    else
        "$bin" style diff "$spacy" "$base" "${head:-HEAD}" || status=$?
    fi
    if [ -s "$json" ]; then
        git -c core.quotePath=false diff --numstat --no-renames "${range[@]}" |
            "$root/tools/scripts/crate-headroom.sh" "$json" ||
            echo "stickler.sh: could not compute crate headroom" >&2
    fi
    exit "$status"
    ;;
esac
exec "$bin" "$@"
