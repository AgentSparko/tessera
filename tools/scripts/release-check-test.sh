#!/usr/bin/env bash
# Runs tools/scripts/release-check.sh against local fixtures and registry stand-ins.
set -euo pipefail

check=$(cd "$(dirname "$0")" && pwd)/release-check.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export RETRY_TRIES=1 RETRY_SLEEP=0

pass() { "$check" "$@" > /dev/null 2>&1 || { echo "expected success: $*" >&2; exit 1; }; }
fail() { ! "$check" "$@" > /dev/null 2>&1 || { echo "expected failure: $*" >&2; exit 1; }; }

# pe <file> <machine bytes> <text>: a file with an MZ header, a PE header and the text.
pe() {
  { printf 'MZ'; head -c 58 /dev/zero; printf '\100\0\0\0'; printf "PE\0\0%b" "$2"; printf '%s' "$3"; } > "$1"
}

win() { # win <name> <exe text> <dll n> <machine>
  local d=$work/$1
  mkdir -p "$d"
  pe "$d/tesserax.exe" "${4:-\144\206}" "$2"
  pe "$d/nvrtc64_${3}_0.dll" '\144\206' x
  pe "$d/nvrtc-builtins64_$3.dll" '\144\206' x
  tar -czf "$work/$1.tar.gz" -C "$d" tesserax.exe "nvrtc64_${3}_0.dll" "nvrtc-builtins64_$3.dll"
}

win ok 'KERNEL32.dll' 130
pass windows "$work/ok.tar.gz"
win crt 'VCRUNTIME140.dll' 130
fail windows "$work/crt.tar.gz"
win x86 'KERNEL32.dll' 130 '\114\001'
fail windows "$work/x86.tar.gz"
mkdir "$work/odd"
pe "$work/odd/tesserax.exe" '\144\206' x
pe "$work/odd/nvrtc64_130_0.dll" '\144\206' x
pe "$work/odd/nvrtc-builtins64_120.dll" '\144\206' x
tar -czf "$work/odd.tar.gz" -C "$work/odd" tesserax.exe nvrtc64_130_0.dll nvrtc-builtins64_120.dll
fail windows "$work/odd.tar.gz"
tar -czf "$work/missing.tar.gz" -C "$work/ok" tesserax.exe nvrtc64_130_0.dll
fail windows "$work/missing.tar.gz"

# assets
mkdir "$work/dist"
for n in cli.json install.sh tesserax-linux-x64 tesserax-linux-arm64 tesserax-darwin-arm64; do echo "$n" > "$work/dist/$n"; done
cp "$work/ok.tar.gz" "$work/dist/tesserax-windows-x64.tar.gz"
(cd "$work/dist" && if command -v sha256sum > /dev/null; then sha256sum tesserax-* install.sh cli.json; else shasum -a 256 tesserax-* install.sh cli.json; fi > SHA256SUMS)
pass assets "$work/dist"
echo changed >> "$work/dist/tesserax-linux-arm64"
fail assets "$work/dist"
echo tesserax-linux-arm64 > "$work/dist/tesserax-linux-arm64"
pass assets "$work/dist"
echo x > "$work/dist/extra"
fail assets "$work/dist"
rm "$work/dist/extra"
grep -v install.sh "$work/dist/SHA256SUMS" > "$work/sums.new"
mv "$work/sums.new" "$work/dist/SHA256SUMS"
fail assets "$work/dist"

# backend
echo '{"backend":"cuda","device_memory_gb":24.0}' | "$check" backend cuda
if echo '{"backend":"host","device_memory_gb":0}' | "$check" backend cuda > /dev/null 2>&1; then exit 1; fi
if echo '{"backend":"cuda","device_memory_gb":24.0}' | "$check" backend rocm > /dev/null 2>&1; then exit 1; fi

# npm and crates readback through stand-ins for the registries
reg=$work/reg
mkdir -p "$reg" "$work/bin"
cat > "$work/bin/npm" <<'EOF'
#!/usr/bin/env bash
spec=$2
name=$(sed -E 's/^(@?[^@]+)(@.*)?$/\1/' <<< "$spec" | tr '/@' '__')
case "$1 $3" in
  "view version") cat "$REG/$name.version" ;;
  "view dist-tags") cat "$REG/$name.tags" ;;
  "view optionalDependencies") cat "$REG/$name.opt" ;;
  "pack --silent") tar -czf "$name.tgz" -C "$REG/$name" package && echo "$name.tgz" ;;
esac
EOF
cat > "$work/bin/curl" <<'EOF'
#!/usr/bin/env bash
u=${*: -1}
cat "$REG/crates_${u##*/}.json" 2> /dev/null || exit 22
EOF
chmod +x "$work/bin/npm" "$work/bin/curl"
export REG=$reg PATH="$work/bin:$PATH"

v=1.2.3
sums=$work/sums
: > "$sums"
for p in linux-x64 linux-arm64 darwin-arm64; do
  d=$reg/_kindlingai_tessera-$p
  mkdir -p "$d/package/bin"
  echo "binary $p" > "$d/package/bin/tesserax"
  h=$(if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi < "$d/package/bin/tesserax" | cut -d' ' -f1)
  echo "$h  tesserax-$p" >> "$sums"
  echo "$v" > "$d.version"
done
echo "$v" > "$reg/_kindlingai_tessera.version"
cat > "$reg/_kindlingai_tessera.opt" <<EOF
{"@kindlingai/tessera-darwin-arm64":"$v","@kindlingai/tessera-linux-arm64":"$v","@kindlingai/tessera-linux-x64":"$v"}
EOF
tags() { for f in "$reg"/_kindlingai_tessera*.version; do echo "$1" > "${f%.version}.tags"; done; }

tags '{"latest":"1.2.2","next":"1.2.3"}'
pass npm canary "$v" "$sums"
fail npm stable "$v" "$sums"
tags '{"latest":"1.2.3","next":"1.2.3"}'
fail npm canary "$v" "$sums"
pass npm stable "$v" "$sums"
tags '{"latest":"1.2.2","next":"1.2.3"}'
echo "binary changed" > "$reg/_kindlingai_tessera-darwin-arm64/package/bin/tesserax"
fail npm canary "$v" "$sums"
echo "binary darwin-arm64" > "$reg/_kindlingai_tessera-darwin-arm64/package/bin/tesserax"
pass npm canary "$v" "$sums"
echo 1.2.2 > "$reg/_kindlingai_tessera-linux-x64.version"
fail npm canary "$v" "$sums"
echo "$v" > "$reg/_kindlingai_tessera-linux-x64.version"
echo '{"@kindlingai/tessera-darwin-arm64":"1.2.2","@kindlingai/tessera-linux-arm64":"1.2.3","@kindlingai/tessera-linux-x64":"1.2.3"}' > "$reg/_kindlingai_tessera.opt"
fail npm canary "$v" "$sums"

echo '{"versions":[{"num":"1.2.3","yanked":false}]}' > "$reg/crates_tessera-command.json"
echo '{"crate":{"max_stable_version":"1.2.2"},"versions":[{"num":"1.2.3-pre","yanked":false},{"num":"1.2.2","yanked":false}]}' > "$reg/crates_tessera-cli.json"
pass crates canary "$v" "$v-pre"
fail crates stable "$v" "$v-pre"
echo '{"crate":{"max_stable_version":"1.2.3"},"versions":[{"num":"1.2.3","yanked":false}]}' > "$reg/crates_tessera-cli.json"
pass crates stable "$v" "$v-pre"
fail crates canary "$v" "$v-pre"
echo release-check ok
