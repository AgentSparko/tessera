#!/usr/bin/env bash
# Unit tests for tools/scripts/ci-plan.sh across PR, push, and merge_group scenarios.
set -euo pipefail

repo_root=$(git rev-parse --show-toplevel)
planner="$repo_root/tools/scripts/ci-plan.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Cache cargo metadata once for fast scenario runs, plus one live uncached check.
meta="$tmp/meta.json"
cargo metadata --no-deps --format-version 1 >"$meta"

pass=0
fail=0
out_file="$tmp/out"

run_case() {
    local files_content=$1
    local diff_content=${2:-}
    local event=${3:-pull_request}
    local labels=${4:-}
    local use_cache=${5:-yes}
    printf '%s' "$files_content" >"$tmp/files"
    printf '%s' "$diff_content" >"$tmp/diff"
    local args=(--files "$tmp/files" --diff "$tmp/diff")
    if [ "$use_cache" = yes ]; then
        args+=(--metadata "$meta")
    fi
    EVENT="$event" PR_LABELS="$labels" "$planner" "${args[@]}" >"$out_file"
}

get_val() {
    awk -F= -v k="$1" '$1 == k { print substr($0, length(k) + 2); exit }' "$out_file"
}

assert_eq() {
    local name=$1 key=$2 want=$3 got
    got=$(get_val "$key")
    if [ "$got" = "$want" ]; then
        pass=$((pass + 1))
    else
        echo "FAIL [$name] $key: want '$want', got '$got'" >&2
        fail=$((fail + 1))
    fi
}

assert_contains() {
    local name=$1 key=$2 needle=$3 got
    got=$(get_val "$key")
    case "$got" in
    *"$needle"*) pass=$((pass + 1)) ;;
    *)
        echo "FAIL [$name] $key: expected to contain '$needle', got '$got'" >&2
        fail=$((fail + 1))
        ;;
    esac
}

assert_not_contains() {
    local name=$1 key=$2 needle=$3 got
    got=$(get_val "$key")
    case "$got" in
    *"$needle"*)
        echo "FAIL [$name] $key: expected NOT to contain '$needle', got '$got'" >&2
        fail=$((fail + 1))
        ;;
    *) pass=$((pass + 1)) ;;
    esac
}

excl='not test(/_kernels_compile$/)'

# 1. Docs and metadata only (live uncached cargo metadata check).
run_case "$(printf 'README.md\nmaps/add-model.toml\nAGENTS.md\n')" "" pull_request "" no
assert_eq docs scope none
assert_eq docs reason 'metadata only'
assert_eq docs build false
assert_eq docs has_rs false
assert_eq docs has_code false
assert_eq docs similarity false
assert_eq docs features false
assert_eq docs features_legs '[]'
assert_eq docs platforms false
assert_eq docs arm64 false
assert_eq docs macos false
assert_eq docs grammar_test false

# 2. release-please PR update.
run_case "$(printf 'CHANGELOG.md\n.release-please-manifest.json\n')"
assert_eq release-please scope none
assert_eq release-please build false
assert_eq release-please has_code false
assert_eq release-please similarity false
assert_eq release-please features false
assert_eq release-please platforms false

# 3. Pure CUDA rules change.
run_case "$(printf 'engine/rules/cuda-linear/src/lib.rs\n')"
assert_eq cuda-only scope scoped
assert_eq cuda-only reason 'crates: tessera-cuda-linear'
assert_eq cuda-only build true
assert_eq cuda-only has_rs true
assert_eq cuda-only has_code true
assert_eq cuda-only similarity true
assert_eq cuda-only has_manifest false
assert_eq cuda-only has_publish false
assert_contains cuda-only clippy_crates '-p tessera-cuda-linear'
assert_contains cuda-only clippy_crates '-p tessera-rules'
assert_contains cuda-only clippy_crates '-p tessera-engine'
assert_not_contains cuda-only clippy_crates '--workspace'
assert_contains cuda-only test_crates '-p tessera-cuda-linear'
assert_contains cuda-only test_crates '-p tessera-rules'
assert_contains cuda-only test_crates '-p tessera-models-dense'
assert_contains cuda-only test_crates '-p tessera-models-moe'
assert_contains cuda-only test_crates '-p tessera-parity'
assert_contains cuda-only test_crates '-p tessera-engine'
assert_not_contains cuda-only test_crates 'tessera-speculate'
assert_not_contains cuda-only test_crates 'tessera-serve'
assert_not_contains cuda-only test_crates 'tessera-metal-linear'
assert_not_contains cuda-only test_crates 'tessera-rocm-linear'
assert_contains cuda-only test_filter "$excl"
assert_contains cuda-only test_filter 'glm53::(whole|module)_test'
assert_contains cuda-only test_filter 'bf16_row_scale_test'
assert_eq cuda-only features false
assert_eq cuda-only features_legs '[]'
assert_eq cuda-only grammar_test false
assert_eq cuda-only platforms true
assert_eq cuda-only platforms_cuda true
assert_eq cuda-only platforms_rocm false
assert_contains cuda-only platforms_filter 'cuda_sm[89]_kernels_compile'
assert_not_contains cuda-only platforms_filter 'rocm_kernels_compile'
assert_eq cuda-only arm64 false
assert_eq cuda-only macos false
assert_eq cuda-only queue_features false

# 4a. Pure ROCm kernels change (no feature flag).
run_case "$(printf 'engine/rules/rocm-kernels/src/lib.rs\n')"
assert_eq rocm-kernels scope scoped
assert_eq rocm-kernels platforms true
assert_eq rocm-kernels platforms_cuda false
assert_eq rocm-kernels platforms_rocm true
assert_contains rocm-kernels platforms_filter 'rocm_kernels_compile'
assert_not_contains rocm-kernels platforms_filter 'cuda_sm'
assert_eq rocm-kernels features false
assert_eq rocm-kernels features_legs '[]'
assert_contains rocm-kernels test_crates '-p tessera-rocm-kernels'
assert_contains rocm-kernels test_crates '-p tessera-models-dense'
assert_not_contains rocm-kernels test_crates 'tessera-models-moe'
assert_not_contains rocm-kernels test_crates 'tessera-speculate'
assert_contains rocm-kernels test_filter 'qwen3::resident_test'
assert_contains rocm-kernels test_filter "$excl"
assert_eq rocm-kernels arm64 false
assert_eq rocm-kernels macos false

# 4b. Pure ROCm linear change (has cfg(feature = "rocm")).
run_case "$(printf 'engine/rules/rocm-linear/src/lib.rs\n')"
assert_eq rocm-linear scope scoped
assert_eq rocm-linear platforms_cuda false
assert_eq rocm-linear platforms_rocm true
assert_eq rocm-linear features true
assert_eq rocm-linear features_legs '["none","rocm"]'
assert_eq rocm-linear queue_features true
assert_eq rocm-linear arm64 false
assert_eq rocm-linear macos false

# 5. Shared CUDA/ROCm change (device-linear).
run_case "$(printf 'engine/rules/device-linear/src/grouped/grouped.cu\nengine/rules/device-linear/src/grouped/mod.rs\n')"
assert_eq shared-gpu scope scoped
assert_eq shared-gpu build true
assert_eq shared-gpu has_rs true
assert_eq shared-gpu has_code true
assert_eq shared-gpu platforms true
assert_eq shared-gpu platforms_cuda true
assert_eq shared-gpu platforms_rocm true
assert_contains shared-gpu platforms_filter 'cuda_sm[89]_kernels_compile'
assert_contains shared-gpu platforms_filter 'rocm_kernels_compile'
assert_eq shared-gpu features true
assert_eq shared-gpu features_legs '["none","cuda","rocm"]'
assert_contains shared-gpu test_crates '-p tessera-device-linear'
assert_contains shared-gpu test_crates '-p tessera-cuda-linear'
assert_contains shared-gpu test_crates '-p tessera-rocm-linear'
assert_not_contains shared-gpu test_crates 'tessera-speculate'
assert_not_contains shared-gpu test_crates 'tessera-metal-linear'
assert_eq shared-gpu arm64 false
assert_eq shared-gpu macos false

# 6. Pure Metal rules change.
run_case "$(printf 'engine/rules/metal-linear/src/lib.rs\n')"
assert_eq metal-only scope scoped
assert_eq metal-only macos true
assert_eq metal-only macos_kernels true
assert_eq metal-only macos_features false
assert_contains metal-only macos_crates '-p tessera-metal-linear'
assert_eq metal-only platforms false
assert_eq metal-only features false
assert_eq metal-only arm64 false
assert_contains metal-only test_crates '-p tessera-metal-linear'
assert_contains metal-only test_crates '-p tessera-rules'
assert_contains metal-only test_crates '-p tessera-models-moe'
assert_contains metal-only test_filter 'inkling2_test'
assert_not_contains metal-only test_crates 'tessera-parity'

# 7a. Frontend-only (non-aarch64 crate).
run_case "$(printf 'frontend/http/src/lib.rs\n')"
assert_eq frontend-http scope scoped
assert_contains frontend-http clippy_crates '-p tessera-http'
assert_contains frontend-http test_crates '-p tessera-http'
assert_not_contains frontend-http test_crates 'tessera-engine'
assert_eq frontend-http test_filter "$excl"
assert_eq frontend-http platforms false
assert_eq frontend-http features false
assert_eq frontend-http arm64 false
assert_eq frontend-http macos false
assert_eq frontend-http grammar_test false

# 7b. Frontend-only (aarch64 crate tessera-serve).
run_case "$(printf 'frontend/serve/src/images.rs\n')"
assert_eq frontend-serve scope scoped
assert_eq frontend-serve arm64 true
assert_contains frontend-serve arm64_crates '-p tessera-serve'
assert_not_contains frontend-serve arm64_crates '--workspace'
assert_eq frontend-serve arm64_filter "$excl"
assert_eq frontend-serve platforms false
assert_eq frontend-serve features false

# 8a. Tools-only (tessera-inspect).
run_case "$(printf 'tools/inspect/src/main.rs\n')"
assert_eq tools-inspect scope scoped
assert_eq tools-inspect clippy_crates '-p tessera-inspect'
assert_eq tools-inspect test_crates '-p tessera-inspect'
assert_eq tools-inspect test_filter "$excl"
assert_eq tools-inspect has_publish false
assert_eq tools-inspect features false
assert_eq tools-inspect platforms false
assert_eq tools-inspect arm64 false
assert_eq tools-inspect macos false

# 8b. Tools-only (tessera-publish).
run_case "$(printf 'tools/publish/src/emit.rs\n')"
assert_eq tools-publish scope scoped
assert_eq tools-publish clippy_crates '-p tessera-publish'
assert_eq tools-publish test_crates '-p tessera-publish'
assert_eq tools-publish has_publish true
assert_eq tools-publish features true
assert_eq tools-publish features_legs '["none","cuda","rocm"]'
assert_eq tools-publish platforms false
assert_eq tools-publish arm64 false
assert_eq tools-publish macos false

# 9a. aarch64 core crate (tessera-host).
run_case "$(printf 'engine/plan/host/src/simd.rs\n')"
assert_eq aarch64-host scope scoped
assert_eq aarch64-host clippy_crates '--workspace'
assert_eq aarch64-host test_crates '--workspace'
assert_eq aarch64-host arm64 true
assert_eq aarch64-host arm64_crates '--workspace'
assert_eq aarch64-host arm64_filter "$excl"

# 9b. aarch64 + macOS frontend crate (tessera-pagecache).
run_case "$(printf 'frontend/pagecache/src/disk.rs\n')"
assert_eq aarch64-ckpt scope scoped
assert_eq aarch64-ckpt arm64 true
assert_contains aarch64-ckpt arm64_crates '-p tessera-pagecache'
assert_not_contains aarch64-ckpt arm64_crates '--workspace'
assert_eq aarch64-ckpt macos true
assert_eq aarch64-ckpt macos_kernels false
assert_eq aarch64-ckpt platforms false

# 10a. Root Cargo.toml (global invalidator).
run_case "$(printf 'Cargo.toml\n')"
assert_eq root-manifest scope full
assert_eq root-manifest build true
assert_eq root-manifest has_rs false
assert_eq root-manifest has_code false
assert_eq root-manifest similarity false
assert_eq root-manifest has_manifest true
assert_eq root-manifest has_publish true
assert_eq root-manifest clippy_crates '--workspace'
assert_eq root-manifest test_crates '--workspace'
assert_eq root-manifest features true
assert_eq root-manifest features_legs '["none","cuda","rocm"]'
assert_eq root-manifest platforms_cuda true
assert_eq root-manifest platforms_rocm true
assert_eq root-manifest arm64 true
assert_eq root-manifest macos true
assert_eq root-manifest macos_features true
assert_eq root-manifest grammar_test true
assert_eq root-manifest queue_features true

# 10b. Crate Cargo.toml inside publish closure.
run_case "$(printf 'frontend/http/Cargo.toml\n')"
assert_eq crate-manifest scope scoped
assert_eq crate-manifest has_manifest true
assert_eq crate-manifest has_publish true
assert_eq crate-manifest features true
assert_eq crate-manifest features_legs '["none","cuda","rocm"]'
assert_eq crate-manifest queue_features true
assert_eq crate-manifest platforms false

# 11. ci-full PR label (JSON array and null/empty handling).
run_case "$(printf 'engine/rules/cuda-linear/src/lib.rs\n')" "" pull_request '["bug","ci-full"]'
assert_eq ci-full-json ci_full true
assert_eq ci-full-json scope full
assert_eq ci-full-json reason 'ci-full label'
assert_eq ci-full-json clippy_crates '--workspace'
assert_eq ci-full-json test_crates '--workspace'
assert_eq ci-full-json platforms_cuda true
assert_eq ci-full-json platforms_rocm true
assert_eq ci-full-json arm64 true
assert_eq ci-full-json macos true
assert_eq ci-full-json grammar_test true

run_case "$(printf 'README.md\n')" "" pull_request 'null'
assert_eq labels-null ci_full false
assert_eq labels-null scope none

run_case "$(printf 'README.md\n')" "" pull_request '[]'
assert_eq labels-empty-json ci_full false
assert_eq labels-empty-json scope none

# 12. Unknown top-level file and empty file list fail closed.
run_case "$(printf 'new-top-level-script.sh\n')"
assert_eq unknown-file scope full
assert_eq unknown-file reason 'no owning crate: new-top-level-script.sh'
assert_eq unknown-file build true
assert_eq unknown-file clippy_crates '--workspace'
assert_eq unknown-file test_crates '--workspace'
assert_eq unknown-file platforms_cuda true
assert_eq unknown-file platforms_rocm true
assert_eq unknown-file arm64 true
assert_eq unknown-file macos true
assert_eq unknown-file features true
assert_eq unknown-file grammar_test true

run_case ""
assert_eq empty-files scope full
assert_eq empty-files build true
assert_eq empty-files has_rs true
assert_eq empty-files similarity true

# 13. Dynamic #[cfg] diff detection on an otherwise isolated tools crate.
run_case "$(printf 'tools/inspect/src/main.rs\n')" "$(printf '+    #[cfg(target_arch = "aarch64")]\n')"
assert_eq dyn-aarch64 arm64 true
assert_eq dyn-aarch64 arm64_crates '-p tessera-inspect'
assert_eq dyn-aarch64 macos false

run_case "$(printf 'tools/inspect/src/main.rs\n')" "$(printf '+    #[cfg(target_os = "macos")]\n')"
assert_eq dyn-macos macos true
assert_eq dyn-macos macos_crates '-p tessera-inspect'
assert_eq dyn-macos macos_features false
assert_eq dyn-macos arm64 false

run_case "$(printf 'tools/inspect/src/main.rs\n')" "$(printf '+    #[cfg(feature = "cuda")]\n')"
assert_eq dyn-cuda features true
assert_eq dyn-cuda features_legs '["none","cuda"]'
assert_eq dyn-cuda queue_features true

run_case "$(printf 'tools/inspect/src/main.rs\n')" "$(printf '+    #[cfg(feature = "llguidance")]\n')"
assert_eq dyn-grammar grammar_test true

# 14. Grammar and Guide paths (decoupled from tessera-engine).
run_case "$(printf 'frontend/grammar/src/lib.rs\n')"
assert_eq grammar-crate scope scoped
assert_eq grammar-crate grammar_test true
assert_eq grammar-crate platforms false

run_case "$(printf 'engine/hooks/src/guide.rs\n')"
assert_eq guide-hooks grammar_test true

run_case "$(printf 'engine/engine/src/lib.rs\n')"
assert_eq guide-engine-lib grammar_test false

run_case "$(printf 'frontend/tasks/src/guided.rs\n')"
assert_eq guided-tasks grammar_test true

# 15. Embedded markdown, lint.toml, and stickler/allow.toml edge cases.
run_case "$(printf 'frontend/command/HELP.md\n')"
assert_eq help-md scope scoped
assert_eq help-md build true
assert_contains help-md clippy_crates '-p tessera-command'

run_case "$(printf 'stickler/allow.toml\n')"
assert_eq allow-toml scope none
assert_eq allow-toml build false
assert_eq allow-toml similarity true

run_case "$(printf 'lint.toml\n')"
assert_eq lint-toml scope none
assert_eq lint-toml build false
assert_eq lint-toml similarity true

# 16. Single model crate scoping.
run_case "$(printf 'engine/models/dense/src/qwen35.rs\n')"
assert_eq model-dense scope scoped
assert_eq model-dense platforms_cuda true
assert_eq model-dense platforms_rocm true
assert_eq model-dense macos true
assert_eq model-dense macos_kernels true
assert_contains model-dense test_crates '-p tessera-models-dense'
assert_contains model-dense test_crates '-p tessera-models'
assert_contains model-dense test_crates '-p tessera-parity'
assert_contains model-dense test_filter 'qwen35'
assert_contains model-dense test_filter 'engine_matches_interpreter'

# 17. push and merge_group event behavior.
run_case "$(printf 'README.md\n')" "" push ""
assert_eq push-docs build false
assert_eq push-docs similarity false
assert_eq push-docs macos false
assert_eq push-docs platforms false

run_case "$(printf 'engine/rules/cuda-linear/src/lib.rs\n')" "" push ""
assert_eq push-cuda build true
assert_eq push-cuda clippy_crates '--workspace'
assert_eq push-cuda test_crates '--workspace'
assert_eq push-cuda arm64 true
assert_eq push-cuda arm64_crates '--workspace'
assert_eq push-cuda grammar_test true
assert_eq push-cuda features true
assert_eq push-cuda features_legs '["none","cuda","rocm"]'
assert_eq push-cuda platforms_cuda true
assert_eq push-cuda platforms_rocm false
assert_eq push-cuda similarity false
assert_eq push-cuda macos false

run_case "$(printf 'tools/inspect/src/main.rs\n')" "" push ""
assert_eq push-tools build true
assert_eq push-tools clippy_crates '--workspace'
assert_eq push-tools platforms false
assert_eq push-tools similarity false
assert_eq push-tools macos false

run_case "$(printf 'engine/rules/cuda-linear/src/lib.rs\n')" "" merge_group ""
assert_eq queue-cuda build true
assert_eq queue-cuda queue_features false
assert_eq queue-cuda similarity false
assert_eq queue-cuda macos false

run_case "$(printf 'engine/gpu/gpukit/src/lib.rs\n')" "" merge_group ""
assert_eq queue-gpukit build true
assert_eq queue-gpukit queue_features true

# 18. Missing/invalid BASE commit fails closed via live git path.
BASE=0000000000000000000000000000000000000000 HEAD=HEAD EVENT=push \
    "$planner" --metadata "$meta" >"$out_file"
assert_eq invalid-base scope full
assert_eq invalid-base build true
assert_eq invalid-base has_rs true
assert_eq invalid-base has_code true
assert_eq invalid-base has_manifest true
assert_eq invalid-base has_install true
assert_eq invalid-base has_publish true
assert_eq invalid-base clippy_crates '--workspace'
assert_eq invalid-base test_crates '--workspace'
assert_eq invalid-base platforms_cuda true
assert_eq invalid-base platforms_rocm true

# 19. A rule that names a crate missing from the workspace fails.
jq 'del(.packages[] | select(.name == "tessera-jit"))' "$meta" >"$tmp/meta-missing.json"
printf 'README.md\n' >"$tmp/files"
if "$planner" --files "$tmp/files" --metadata "$tmp/meta-missing.json" >/dev/null 2>"$tmp/err"; then
    echo "FAIL [missing-crate] planner accepted a missing crate" >&2
    fail=$((fail + 1))
elif grep -q 'unknown crates in rules: tessera-jit' "$tmp/err"; then
    pass=$((pass + 1))
else
    echo "FAIL [missing-crate] unexpected error: $(cat "$tmp/err")" >&2
    fail=$((fail + 1))
fi

echo "ci-plan-test: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
