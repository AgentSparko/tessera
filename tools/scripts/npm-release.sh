#!/usr/bin/env bash
# Usage: npm-release.sh <package>
# Publishes target/publish/npm/<package> at $VERSION under the `next` tag and
# waits until the registry serves its tarball. When $PUBLISH is not true it
# does a dry run. A version npm already serves is skipped, so a rerun is safe.
# Trusted publishing cannot list or approve staged versions.
# Needs VERSION, PUBLISH and PUBLIC.
# Set WAIT_SERVED=false to skip the registry wait after publish.
set -euo pipefail
pkg=$1
wait_served=${WAIT_SERVED:-true}
case "$wait_served" in
  true | false) ;;
  *)
    echo "::error::WAIT_SERVED must be true or false, got: $wait_served" >&2
    exit 1
    ;;
esac
dir="target/publish/npm/$pkg"
registry=https://registry.npmjs.org
tarball="$registry/$pkg/-/${pkg#*/}-$VERSION.tgz"

flags=(--access public --tag next)
if [ "$PUBLISH" != true ]; then
  (cd "$dir" && npm publish "${flags[@]}" --dry-run)
  exit 0
fi
: "${ACTIONS_ID_TOKEN_REQUEST_URL:?npm publish requires id-token: write}"
: "${ACTIONS_ID_TOKEN_REQUEST_TOKEN:?Missing GitHub Actions OIDC credentials}"
if [ "$PUBLIC" = true ]; then
  flags+=(--provenance)
fi

served() {
  curl -sfI --max-time 15 -H 'Cache-Control: no-cache' "$tarball?t=$(date +%s)" >/dev/null
}

if [ "$(npm view "$pkg@$VERSION" version 2>/dev/null || true)" = "$VERSION" ]; then
  echo "$pkg@$VERSION is already on npm, skipping publish"
else
  log=$(mktemp)
  trap 'rm -f "$log"' EXIT
  if ! (cd "$dir" && npm publish "${flags[@]}") 2>&1 | tee "$log"; then
    if grep -q 'previously staged version' "$log"; then
      echo "::error::npm has staged $pkg@$VERSION. Run 'npm stage list $pkg' with 2FA and approve or reject the staged version before retrying."
    fi
    exit 1
  fi
fi

if [ "$wait_served" = false ]; then
  echo "skipping registry wait for $pkg@$VERSION (WAIT_SERVED=false)"
  exit 0
fi

# npx caches an install that ran before a platform tarball became available,
# so the launcher waits for every platform package to be served.
for i in $(seq 120); do
  if served; then
    echo "$tarball is served"
    exit 0
  fi
  if [ $((i % 8)) = 1 ]; then
    echo "waiting for $tarball"
  fi
  sleep 15
done
echo "::error::$tarball not served after 30 minutes. Check 'npm stage list $pkg' with 2FA before retrying."
exit 1
