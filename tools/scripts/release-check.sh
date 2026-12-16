#!/usr/bin/env bash
# Checks that decide whether a release candidate is complete.
#
#   release-check.sh assets <dir>
#       <dir> holds the four binaries, install.sh, cli.json and a SHA256SUMS that matches.
#   release-check.sh windows <archive>
#       The Windows archive holds tesserax.exe and one matching NVRTC DLL pair,
#       all x64 PE files, and the exe does not import the dynamic C runtime.
#   release-check.sh backend <name>
#       Reads `tesserax machine` output on stdin and requires that backend.
#   release-check.sh npm <canary|exists|stable> <version> <sums>
#       Reads the four npm packages back from the registry. canary needs the
#       `next` tag on <version> and `latest` elsewhere. stable needs `latest`
#       on <version>. Platform binaries must equal the entries of <sums>.
#   release-check.sh crates <canary|stable> <version> <cli-version>
#       Reads the crates back from crates.io. canary needs <cli-version> and
#       no stable tessera-cli <version>. stable needs tessera-cli <version>
#       as the newest stable version.
#
# Registry checks run RETRY_TRIES times, RETRY_SLEEP seconds apart.
set -euo pipefail

die() {
  echo "::error::$*" >&2
  exit 1
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1
}

retry() {
  local i
  for i in $(seq "${RETRY_TRIES:-20}"); do
    "$@" && return 0
    [ "$i" = "${RETRY_TRIES:-20}" ] || sleep "${RETRY_SLEEP:-15}"
  done
  return 1
}

check_assets() {
  local dir=$1 want have listed name sum
  want=$(printf '%s\n' SHA256SUMS cli.json install.sh tesserax-darwin-arm64 tesserax-linux-arm64 tesserax-linux-x64 tesserax-windows-x64.tar.gz | LC_ALL=C sort)
  have=$(find "$dir" -mindepth 1 -maxdepth 1 -exec basename {} \; | LC_ALL=C sort)
  [ "$have" = "$want" ] || die "release assets are not the expected set: $(echo "$have" | tr '\n' ' ')"
  listed=$(awk '{sub(/^\*/, "", $2); print $2}' "$dir/SHA256SUMS" | LC_ALL=C sort)
  [ "$listed" = "$(grep -vx SHA256SUMS <<< "$want")" ] || die "SHA256SUMS lists: $(echo "$listed" | tr '\n' ' ')"
  while read -r sum name; do
    name=${name#\*}
    [ "$(sha256 < "$dir/$name")" = "$sum" ] || die "$name does not match SHA256SUMS"
  done < "$dir/SHA256SUMS"
}

# Prints the MZ and PE headers and the machine type of an x64 PE file.
pe_header() {
  local off
  off=$(od -An -tu4 -j60 -N4 "$1" | tr -d ' ')
  { od -An -tx1 -N2 "$1"; od -An -tx1 -j"$off" -N6 "$1"; } | tr -d ' \n'
}

check_windows() {
  local archive=$1 have want n tmp f
  have=$(tar -tzf "$archive" | LC_ALL=C sort)
  n=$(sed -n 's/^nvrtc64_\([0-9][0-9]*\)_0\.dll$/\1/p' <<< "$have")
  [ -n "$n" ] || die "$archive has no nvrtc64_<N>_0.dll"
  want=$(printf '%s\n' "nvrtc-builtins64_$n.dll" "nvrtc64_${n}_0.dll" tesserax.exe | LC_ALL=C sort)
  [ "$have" = "$want" ] || die "$archive holds: $(echo "$have" | tr '\n' ' ')"
  [ "$(tar -tvzf "$archive" | cut -c1 | sort -u)" = - ] || die "$archive holds an entry that is not a file"
  tmp=$(mktemp -d)
  tar -xzf "$archive" -C "$tmp"
  for f in $have; do
    [ "$(pe_header "$tmp/$f")" = 4d5a504500006486 ] || die "$f is not an x64 PE file"
  done
  if grep -aiqE 'vcruntime|msvcp' "$tmp/tesserax.exe"; then
    die "tesserax.exe imports the dynamic C runtime"
  fi
  rm -rf "$tmp"
}

check_backend() {
  jq -e --arg b "$1" '.backend == $b and .device_memory_gb > 0' > /dev/null || die "this machine does not run the $1 backend"
}

npm_package() {
  local mode=$1 v=$2 sums=$3 name=$4 tmp=$5 pkg tags file want have
  pkg=@kindlingai/$name
  [ "$(npm view "$pkg@$v" version 2> /dev/null || true)" = "$v" ] || { echo "$pkg@$v is not served"; return 1; }
  tags=$(npm view "$pkg" dist-tags --json) || return 1
  case "$mode" in
    canary) jq -e --arg v "$v" '.next == $v and (.latest // "") != $v' <<< "$tags" > /dev/null || { echo "$pkg tags: $tags"; return 1; } ;;
    stable) jq -e --arg v "$v" '.latest == $v' <<< "$tags" > /dev/null || { echo "$pkg tags: $tags"; return 1; } ;;
  esac
  if [ "$name" = tessera ]; then
    npm view "$pkg@$v" optionalDependencies --json | jq -e --arg v "$v" '
      (keys | sort) == ["@kindlingai/tessera-darwin-arm64", "@kindlingai/tessera-linux-arm64", "@kindlingai/tessera-linux-x64"]
      and all(.[]; . == $v)' > /dev/null || { echo "$pkg does not pin the platform packages at $v"; return 1; }
    return 0
  fi
  want=$(awk -v n="tesserax-${name#tessera-}" '{sub(/^\*/, "", $2)} $2 == n {print $1}' "$sums")
  [ -n "$want" ] || die "$sums has no tesserax-${name#tessera-}"
  file=$(cd "$tmp" && npm pack "$pkg@$v" --silent)
  have=$(tar -xzOf "$tmp/$file" package/bin/tesserax | sha256)
  [ "$have" = "$want" ] || die "$pkg@$v holds a binary that differs from the release asset"
}

check_npm() {
  local mode=$1 v=$2 sums=$3 tmp name
  tmp=$(mktemp -d)
  for name in tessera-linux-x64 tessera-linux-arm64 tessera-darwin-arm64 tessera; do
    retry npm_package "$mode" "$v" "$sums" "$name" "$tmp" || die "npm readback failed for @kindlingai/$name@$v ($mode)"
  done
  rm -rf "$tmp"
}

crate_json() {
  curl -sf --max-time 30 -A tessera-release-check "https://crates.io/api/v1/crates/$1"
}

crates_state() {
  local mode=$1 v=$2 cli=$3 doc
  doc=$(crate_json tessera-cli) || return 1
  crate_json tessera-command | jq -e --arg v "$v" '.versions | any(.num == $v and (.yanked | not))' > /dev/null || { echo "tessera-command $v is not on crates.io"; return 1; }
  case "$mode" in
    canary) jq -e --arg c "$cli" --arg v "$v" '(.versions | any(.num == $c and (.yanked | not))) and .crate.max_stable_version != $v' <<< "$doc" > /dev/null ;;
    stable) jq -e --arg v "$v" '.crate.max_stable_version == $v and (.versions | any(.num == $v and (.yanked | not)))' <<< "$doc" > /dev/null ;;
  esac || { echo "tessera-cli does not match the $mode state"; return 1; }
}

case "${1:-}" in
  assets) check_assets "$2" ;;
  windows) check_windows "$2" ;;
  backend) check_backend "$2" ;;
  npm) check_npm "$2" "$3" "$4" ;;
  crates) retry crates_state "$2" "$3" "$4" || die "crates.io readback failed for tessera-cli ($2)" ;;
  *) die "usage: release-check.sh assets|windows|backend|npm|crates ..." ;;
esac
