# CI plan rules for ci-plan.sh. Prints key=value lines for GITHUB_OUTPUT.

def lines: split("\n") | map(select(length > 0));
def trim: sub("^\\s+"; "") | sub("\\s+$"; "");
def sample: if length > 10 then (.[:10] | join(" ")) + " +\(length - 10) more" else join(" ") end;

($files_raw | lines | unique) as $paths |
($meta[0].workspace_root | rtrimstr("/")) as $root |
($meta[0].packages | map({
  name,
  dir: (.manifest_path | ltrimstr($root + "/") | rtrimstr("/Cargo.toml")),
  deps_all: ([.dependencies[].name] | unique),
  deps_normal: ([.dependencies[] | select(.kind == null or .kind == "build") | .name] | unique)
})) as $pkgs |
($pkgs | sort_by(-(.dir | length))) as $pkgs_by_prefix |
($pkgs | map({key: .name, value: .}) | from_entries) as $pkg_map |

# Fails when a rule names a crate that is not in the workspace.
def known:
  (. - ($pkgs | map(.name))) as $unknown |
  if $unknown == [] then . else error("ci-plan: unknown crates in rules: " + ($unknown | join(" "))) end;

def owner($p):
  first($pkgs_by_prefix[] | .dir as $d | select($p == $d or ($p | startswith($d + "/"))) | .name) // null;

def owners($raw): [$raw | lines[] | owner(.) | select(. != null)] | unique;
def named($re): [$pkgs[].name | select(test($re))];
def under($prefix): [$pkgs[] | select(.dir | startswith($prefix)) | .name];
def keep($list): map(select(. as $x | $list | index($x) != null));
def intersects($a; $b): ($a | any(. as $x | $b | index($x) != null));
def fmt_pkgs($list): ($list | unique | map("-p " + .) | join(" "));

def rdeps_all($start):
  def step($seen):
    ($seen + ($pkgs | map(select(.deps_all | any(. as $d | $seen | index($d)))) | map(.name))) | unique;
  $start | known | unique | until(step(.) == .; step(.));

def fdeps_normal($start):
  def step($seen):
    ($seen + ($seen | map($pkg_map[.].deps_normal[]) | map(select($pkg_map[.] != null)))) | unique;
  $start | known | unique | until(step(.) == .; step(.));

def is_global($p):
  $p == "Cargo.toml" or
  $p == "Cargo.lock" or
  $p == "rust-toolchain.toml" or
  $p == "clippy.toml" or
  $p == ".cargo/config.toml" or
  $p == ".config/nextest.toml" or
  $p == ".github/workflows/ci.yml" or
  $p == ".github/workflows/macos.yml" or
  $p == "tools/scripts/ci-plan.sh" or
  $p == "tools/scripts/ci-plan.jq" or
  $p == "tools/scripts/test-runner.sh";

def is_metadata($p):
  (($p | endswith(".md")) and $p != "frontend/command/HELP.md") or
  ($p | startswith("maps/")) or
  ($p | startswith("stickler/")) or
  ($p | startswith(".agents/")) or
  $p == "lint.toml" or
  $p == ".release-please-manifest.json" or
  $p == "release-please-config.json" or
  $p == ".github/tier-setters.txt" or
  $p == ".github/generated-paths.txt" or
  $p == "LICENSE";

def is_code_file($p):
  if ($ext_re | length) == 0 then true
  else ($p | test("\\.(" + $ext_re + ")$"))
  end;

def is_guide_path($p):
  $p == "engine/hooks/src/guide.rs" or
  $p == "engine/hooks/src/guide_test.rs" or
  ($p | startswith("engine/hooks/src/guide/")) or
  ($p | startswith("engine/engine/src/guide")) or
  $p == "frontend/tasks/src/guided.rs" or
  ($p | startswith("frontend/tasks/src/guided/"));

# PR_LABELS is empty, null, a JSON array, or a comma or newline list.
($labels | trim) as $labels_t |
(
  if $labels_t == "" or $labels_t == "null" then false
  elif ($labels_t | startswith("[")) then ($labels_t | fromjson | index("ci-full") != null)
  else ($labels_t | split("[,\n]"; null) | map(trim) | index("ci-full") != null)
  end
) as $ci_full |

# New cfg guards in the diff start the matching platform jobs.
($diff_raw | lines | map(select(test("^[+-]") and (test("^(\\+\\+\\+|---)") | not)))) as $diff_lines |
def diff_has($re): $diff_lines | any(test($re));
{
  aarch64: diff_has($re_aarch64),
  macos: diff_has($re_macos),
  cuda: diff_has($re_cuda),
  rocm: diff_has($re_rocm),
  intel: diff_has($re_intel),
  tern: diff_has($re_tern),
  grammar: diff_has($re_grammar)
} as $dyn |

($base_missing or ($paths | length) == 0) as $empty_or_missing |
(fdeps_normal(["tessera-engine"]) + under("frontend/") | unique) as $publish_crates |

($empty_or_missing or ($paths | any(endswith(".rs")))) as $has_rs |
($empty_or_missing or ($paths | any(is_code_file(.)))) as $has_code |
($empty_or_missing or ($paths | any(. == "Cargo.toml" or . == "Cargo.lock" or endswith("/Cargo.toml")))) as $has_manifest |
($empty_or_missing or ($paths | any(. == "tools/publish/install.sh" or . == "tools/scripts/install-test.sh" or . == "tools/scripts/release-check.sh" or . == "tools/scripts/release-check-test.sh"))) as $has_install |
(
  $empty_or_missing or
  ($paths | any(startswith("tools/publish/") or . == "Cargo.toml" or . == "Cargo.lock")) or
  ($paths | any(endswith("/Cargo.toml") and (owner(.) as $o | $o != null and ($publish_crates | index($o) != null))))
) as $has_publish |

($paths | map(select(is_global(.)))) as $globals |
($paths | map(select((is_global(.) | not) and (is_metadata(.) | not)))) as $non_meta |
($non_meta | map(select(owner(.) == null))) as $unmatched |
($non_meta | map(owner(.) | select(. != null)) | unique) as $touched |

[
  (if $base_missing then "no base commit" elif ($paths | length) == 0 then "no changed files" else empty end),
  (if $ci_full then "ci-full label" else empty end),
  ($globals | if length > 0 then "global: " + sample else empty end),
  ($unmatched | if length > 0 then "no owning crate: " + sample else empty end)
] as $full_reasons |
(
  if $full_reasons != [] then "full"
  elif $touched == [] then "none"
  else "scoped"
  end
) as $scope |
(
  if $scope == "full" then $full_reasons | join(", ")
  elif $scope == "none" then "metadata only"
  else "crates: " + ($touched | sample)
  end
) as $reason |
($scope != "none") as $build |
($event != "push" and $event != "merge_group") as $pr_event |

def gated(f): $build and ($scope == "full" or f);

(
  $pr_event and (
    $empty_or_missing or
    ($ext_re | length) == 0 or
    $has_code or
    ($paths | any(. == "lint.toml")) or
    (($allow_path | length) > 0 and ($paths | any(. == $allow_path)))
  )
) as $similarity |

# Backend families come from crate names, so a new backend crate joins its family.
(named("^tessera-cuda-") - named("^tessera-cuda-rocm-")) as $cuda_only |
named("^tessera-rocm-") as $rocm_only |
(named("^tessera-cuda-rocm-") + (["tessera-device-linear"] | known)) as $gpu_shared |
named("^tessera-metal-") as $metal_only |
named("^tessera-intel-") as $intel_only |
($cuda_only + $rocm_only + $gpu_shared) as $gpu_backends |
under("frontend/") as $frontend_crates |
(under("tools/") + under("examples/")) as $tools_crates |

def target($pkg; $expr): {pkg: ([$pkg] | known | .[0]), expr: $expr};
def parity($re): target("tessera-parity"; "test(/^(" + $re + ")::/)");
parity("glm53::(whole|module)_test|kimi_k31::extra_test|qwen3::resident_test") as $t_gpu_parity |
target("tessera-engine"; "(binary_id(tessera-engine::bf16_row_scale_test) | test(/^schedule_test::/))") as $t_engine_gpu |
target("tessera-engine"; "((binary_id(tessera-engine::engine_test) & test(=engine_matches_interpreter)) | (binary_id(tessera-engine) & test(=target_test::engine_lowering_report)))") as $t_engine_models |
{
  "tessera-models-dense": parity("eg2|ergo|gemma4|granite|nanogpt|qwen2|qwen3|qwen35|qwen3_asr|qwen4_dense|qwen4_moe|smollm2"),
  "tessera-models-moe": parity("deepseek|ergo|ernie55|glm53|hy4|inkling2|kimi_k31"),
  "tessera-models-diffusion": target("tessera-bundle"; "test(/^sprite::sprite_test::/)"),
  "tessera-models-encoders": parity("nemotron_parse|qwen3_vl|tagger")
} as $model_tests |
(["tessera-rules", "tessera-models-dense", "tessera-models-encoders", "tessera-models"] + ($model_tests | keys) | known) as $_ |
["tessera-rules", "tessera-models-dense", "tessera-models-encoders"] as $rocm_models |
($rocm_models + ["tessera-models-moe"]) as $gpu_models |
($gpu_backends + $metal_only + $intel_only + ($model_tests | keys) + $frontend_crates + $tools_crates | unique) as $isolated |

(rdeps_all($touched)) as $r_all |
(
  $scope == "full" or
  ($event == "push" and $build) or
  ($touched | any(. as $c | $isolated | index($c) == null))
) as $workspace_wide |

# Tests to run when only isolated crates change: whole packages plus filtered ones.
def crate_tests($c):
  def in_list($list): $list | index($c) != null;
  if in_list($cuda_only) then
    {full: ([$c] + $gpu_models), targeted: [$t_gpu_parity, $t_engine_gpu]}
  elif in_list($rocm_only) then
    {full: ([$c] + $rocm_models), targeted: [parity("qwen3::resident_test")]}
  elif in_list($gpu_shared) then
    {full: ([$c] + $gpu_models + (rdeps_all([$c]) | keep($gpu_backends))), targeted: [$t_gpu_parity, $t_engine_gpu]}
  elif in_list($metal_only) then
    {full: [$c, "tessera-rules"], targeted: [target("tessera-models-moe"; "binary_id(tessera-models-moe::inkling2_test)")]}
  elif in_list($intel_only) then
    {full: [$c, "tessera-rules"], targeted: []}
  elif ($model_tests | has($c)) then
    {full: [$c, "tessera-models"], targeted: [$model_tests[$c], $t_engine_models]}
  elif in_list($frontend_crates + $tools_crates) then
    {full: rdeps_all([$c]), targeted: []}
  else
    error("ci-plan: no test scope for isolated crate " + $c)
  end;

"not test(/_kernels_compile$/)" as $excl |
(
  if ($build | not) then
    {clippy_crates: "", test_crates: "", test_filter: ""}
  elif $workspace_wide then
    {clippy_crates: "--workspace", test_crates: "--workspace", test_filter: $excl}
  else
    ($touched | map(crate_tests(.))) as $parts |
    ($parts | map(.full[]) | unique) as $full_pkgs |
    (
      $parts | map(.targeted[])
      | map(select(.pkg as $p | $full_pkgs | index($p) == null))
      | group_by(.pkg)
      | map({pkg: .[0].pkg, expr: (map(.expr) | unique | join(" | "))})
    ) as $targeted_pkgs |
    (
      if $targeted_pkgs == [] then
        $excl
      else
        (
          ($full_pkgs | map("package(=" + . + ")")) +
          ($targeted_pkgs | map("(package(=" + .pkg + ") & (" + .expr + "))"))
          | join(" | ")
        ) as $inc |
        "(" + $inc + ") & " + $excl
      end
    ) as $tf |
    {
      clippy_crates: fmt_pkgs($r_all),
      test_crates: fmt_pkgs($full_pkgs + ($targeted_pkgs | map(.pkg))),
      test_filter: $tf
    }
  end
) as $scopes |

# Gated crates come from a source scan. The extra crates hold no cfg code of their own.
(["tessera-device", "tessera-device-linear", "tessera-engine", "tessera-run"] | known) as $feature_forwarders |
(owners($src_cuda) + $feature_forwarders) as $cuda_feature_crates |
(owners($src_rocm) + $feature_forwarders) as $rocm_feature_crates |
(owners($src_aarch64) + fdeps_normal(["tessera-host", "tessera-jit", "tessera-gpukit", "tessera-platform"])) as $arm64_gate |
(owners($src_macos) + fdeps_normal(["tessera-codegen", "tessera-lower", "tessera-gpukit", "tessera-platform"])) as $macos_gate |

(
  ["tessera-attention", "tessera-codegen", "tessera-fused", "tessera-kernel-macro", "tessera-kernels", "tessera-linear",
   "tessera-lower", "tessera-models-core", "tessera-models-dense", "tessera-models-moe", "tessera-platform", "tessera-rules"]
  | known
) as $kernel_core |
($kernel_core + fdeps_normal(["tessera-codegen", "tessera-lower", "tessera-platform"])) as $kernel_gate |
((["tessera-device", "tessera-device-grid"] | known) + $gpu_shared + $kernel_gate) as $device_kernel_gate |
(["tessera-grammar", "tessera-tokenize"] | known) as $grammar_crates |

(
  if ($build | not) then []
  elif $scope == "full" or $event == "push" or $has_manifest or $has_publish then
    ["none", "cuda", "rocm"]
  else
    (intersects($touched; $cuda_feature_crates) or $dyn.cuda or $dyn.intel) as $need_cuda |
    (intersects($touched; $rocm_feature_crates) or $dyn.rocm) as $need_rocm |
    ($need_cuda or $need_rocm or $dyn.tern) as $need_none |
    ((if $need_none then ["none"] else [] end) +
     (if $need_cuda then ["cuda"] else [] end) +
     (if $need_rocm then ["rocm"] else [] end))
  end
) as $features_legs |

(
  $has_manifest or
  intersects($touched; $cuda_feature_crates + $rocm_feature_crates) or
  $dyn.cuda or $dyn.rocm or $dyn.intel
) as $feature_sensitive |

gated(
  $event == "push" or
  intersects($touched; $grammar_crates) or
  ($paths | any(is_guide_path(.))) or
  $dyn.grammar
) as $grammar_test |

gated(intersects($touched; $cuda_only + $device_kernel_gate) or ($paths | any(test("\\.(cu|cuh)$")))) as $platforms_cuda |
gated(intersects($touched; $rocm_only + $device_kernel_gate) or ($paths | any(test("\\.hip$|/hiprtc\\.h$")))) as $platforms_rocm |
($platforms_cuda or $platforms_rocm) as $platforms |
(
  [
    (if $platforms_cuda then "test(/^cuda_sm[89]_kernels_compile$/)" else empty end),
    (if $platforms_rocm then "test(=rocm_kernels_compile)" else empty end),
    (if $platforms then "test(=kernel_files_agree)" else empty end)
  ] | join(" | ")
) as $platforms_filter |

gated($event == "push" or intersects($touched; $arm64_gate) or $dyn.aarch64) as $arm64 |

($pr_event and gated(intersects($touched; $metal_only + $kernel_gate) or ($paths | any(endswith(".metal"))))) as $macos_kernels |
($pr_event and gated($macos_kernels or intersects($touched; $macos_gate) or $dyn.macos or $has_install)) as $macos |

"scope=\($scope)",
"reason=\($reason)",
"ci_full=\($ci_full)",
"build=\($build)",
"has_rs=\($has_rs)",
"has_code=\($has_code)",
"similarity=\($similarity)",
"has_manifest=\($has_manifest)",
"has_install=\($has_install)",
"has_publish=\($has_publish)",
"clippy_crates=\($scopes.clippy_crates)",
"test_crates=\($scopes.test_crates)",
"test_filter=\($scopes.test_filter)",
"features=\($features_legs != [])",
"features_legs=\($features_legs | tojson)",
"grammar_test=\($grammar_test)",
"platforms=\($platforms)",
"platforms_cuda=\($platforms_cuda)",
"platforms_rocm=\($platforms_rocm)",
"platforms_filter=\($platforms_filter)",
"arm64=\($arm64)",
"arm64_crates=\(if $arm64 then $scopes.test_crates else "" end)",
"arm64_filter=\(if $arm64 then $scopes.test_filter else "" end)",
"macos=\($macos)",
"macos_crates=\(if $macos then $scopes.clippy_crates else "" end)",
"macos_features=\($macos and gated($feature_sensitive))",
"macos_kernels=\($macos_kernels)",
"queue_features=\(gated($feature_sensitive))"
