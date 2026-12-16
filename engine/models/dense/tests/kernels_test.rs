//! Each GPU toolkit compiles every kernel small models plan.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform, backend_of, rows};
use tessera_lower::form::{BF16_FORM, FP8_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_models_core::shared::Swiglu;
use tessera_models_dense::decoder::{Config, Moe, stepper};
use tessera_models_moe::mla;
use tessera_rules as _;
use tessera_run::kernel_text;
use tessera_run_device::testing::host;
use tessera_testkit::tools::{
    CUDA_FLAGS, CUDA_SUFFIX_MIN, CacheConfig, CompileJob, HIPRTC_H, JobOutcome, ROCM_FLAGS, Sha256,
    assemble_ptx, cache_config, compile_jobs, compiler_id, cuda_arch_groups, cuda_sm, job_digest,
    known_digests, parse_cache_config, ptx_digest, read_cache, resolve_jobs, run_jobs, sha256_hex,
    sha256_parts, tool_version,
};
use tessera_testkit::{graphs, run, scratch, toolkit};
use tessera_trace::DimName::{Context, Rows, Seqs};
use tessera_trace::Norm;

/// Compiler target `target` of `backend` with `lanes`, as a platform.
fn platform(backend: Backend, target: &str, lanes: usize) -> Platform {
    if let Some(p) = Platform::preset(backend.name(), target) {
        return p;
    }
    Platform::new(Asked {
        backend: backend.name(),
        arch: target.into(),
        name: target.into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits {
            lanes,
            ..tessera_gpukit::Limits::assumed()
        },
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

/// Each table row's compiler targets on `backend`, as platforms.
fn platforms(backend: Backend) -> Vec<Platform> {
    let name = backend.name();
    let lanes = tessera_gpukit::Limits::assumed().lanes;
    let mut out = Vec::new();
    for row in rows().iter().filter(|r| backend_of(r) == name) {
        for target in &row.check {
            out.push(platform(backend, target, lanes));
        }
    }
    out
}

/// A 64-lane compiler target, where `backend` has one.
fn wide(backend: Backend) -> Option<Platform> {
    (backend.name() == "rocm").then(|| platform(backend, "gfx942", 64))
}

/// One decode step of sink attention.
const SINK_DECODE: &str = r#"{"queries": {"step": 1}, "seqs": 4, "context": 64, "heads": 24,
    "kv_heads": 8, "head_dim": 128, "picks": 0, "sinks": true, "scale": 0.1, "mask": "Causal"}"#;

/// Each kernel text small models plan for matching targets.
fn planned(backend: Backend, keep: impl Fn(&str) -> bool) -> BTreeMap<String, BTreeSet<String>> {
    let graphs = [
        stepper::<Norm, Swiglu>(&Config::qwen3_small()),
        stepper::<Norm, Moe>(&Config::qwen3_moe_small()),
        mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small()),
        // Sink attention plans the ROCm ragged decode and flash kernels.
        graphs::listed(&serde_json::from_str(SINK_DECODE).unwrap()),
    ];
    // MXFP8 weights and FP8 KV cover the e4m3 kernels.
    let mxfp8 = Pins::all(named("mxfp8").unwrap())
        .pin("embed", BF16_FORM)
        .pin("head", BF16_FORM)
        .pin("*.norm", BF16_FORM)
        .pin("*.q_norm", BF16_FORM)
        .pin("*.kv_norm", BF16_FORM)
        .pin("*.k_norm", BF16_FORM)
        .pin("*.k_bias", BF16_FORM)
        .pin("*.mlp_norm.*", BF16_FORM)
        .pin("norm", BF16_FORM)
        .pin("*.router", BF16_FORM)
        .pin("*.router_bias", BF16_FORM)
        .pin("*.weights", BF16_FORM);
    let pins = [
        Pins::default(),
        Pins::all(BF16_FORM).activations(BF16_FORM),
        mxfp8,
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
    ];
    // sm_80+ tests BF16 activations and 8-bit forms.
    let arch_pins = |arch: &str| {
        // 75 means sm_7.5: the number is major plus minor digits.
        let num = arch.trim_start_matches("sm_").parse::<u32>().unwrap_or(0);
        if num >= 80 {
            pins.to_vec()
        } else if num >= 70 {
            vec![Pins::default(), Pins::all(BF16_FORM)]
        } else {
            vec![Pins::default()]
        }
    };
    let active: Vec<Platform> = platforms(backend)
        .into_iter()
        .chain(wide(backend))
        .filter(|p| keep(&p.arch))
        .collect();
    let mut texts: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for platform in &active {
        let pins = arch_pins(&platform.arch);
        for (g, pins) in graphs.iter().flat_map(|g| pins.iter().map(move |p| (g, p))) {
            let device = Device::guess(&host())
                .on(platform.clone())
                .pinned(pins.clone());
            for rows in [1, 64] {
                let sizes = [(Seqs, 4), (Rows, rows), (Context, 64)];
                // Some tables cannot cover every form. Nothing to compile.
                let Ok(plan) = lower(g, 0, &sizes, &device) else {
                    println!("{} rows={rows}: does not lower, skipped", platform.arch);
                    continue;
                };
                for step in &plan.steps {
                    let text = kernel_text(step, backend);
                    texts.entry(text).or_default().insert(platform.arch.clone());
                }
            }
        }
    }
    let check_targets: Vec<String> = platforms(backend)
        .into_iter()
        .map(|p| p.arch)
        .filter(|a| keep(a))
        .collect();
    for m in tessera_lower::module::MODULES.iter() {
        if m.backend().map(|b| b.name()) != Some(backend.name()) {
            continue;
        }
        assert_eq!(m.keys, [m.rule]);
        // Each knob end must compile for each target.
        for (_, text) in m.ends() {
            let targets = texts.entry(text.into()).or_default();
            targets.extend(check_targets.iter().cloned());
        }
    }
    texts
}

const CUDA_PTXAS_FLAGS: &str = "ptxas -O1 -o /dev/null (retry -O3)";
const METAL_FLAGS: &str = "xcrun -sdk macosx metal -c -o /dev/null";

struct BackendSpec<'a> {
    backend: Backend,
    tag: &'a str,
    ptx_tag: Option<&'a str>,
    ext: &'a str,
    each: bool,
    group_cuda: bool,
    version_cmd: (&'a str, &'a [&'a str]),
    flags: String,
    header: Option<&'a str>,
}

fn build_jobs(
    planned: BTreeMap<String, BTreeSet<String>>,
    each: bool,
    group_cuda: bool,
) -> Vec<CompileJob> {
    let mut jobs = Vec::new();
    for (text, targets) in planned {
        if group_cuda {
            for mut group in cuda_arch_groups(&text, &targets, CUDA_SUFFIX_MIN) {
                let target = group.remove(0);
                jobs.push(CompileJob {
                    text: text.clone(),
                    target,
                    extras: group,
                });
            }
            continue;
        }
        for target in targets.into_iter().take(if each { usize::MAX } else { 1 }) {
            jobs.push(CompileJob {
                text: text.clone(),
                target,
                extras: Vec::new(),
            });
        }
    }
    jobs
}

/// Compiles planned texts in parallel, per target when `each`.
fn compile_all(
    spec: BackendSpec<'_>,
    keep: impl Fn(&str) -> bool,
    step: impl Fn(&Path, &str, &CompileJob, &[&str], &dyn Fn(&str) -> bool) -> Vec<JobOutcome> + Sync,
) {
    let dir = scratch(&format!("compiles-{}", spec.tag));
    std::fs::create_dir_all(&dir).unwrap();
    let jobs = build_jobs(planned(spec.backend, keep), spec.each, spec.group_cuda);
    let width = compile_jobs();
    for w in 0..width.max(1).min(jobs.len()) {
        let wdir = dir.join(format!("w{w}"));
        std::fs::create_dir_all(&wdir).unwrap();
        std::fs::write(wdir.join("hiprtc.h"), HIPRTC_H).unwrap();
    }
    let cache = cache_config();
    let compiler = cache.as_ref().map(|_| {
        let ver = tool_version(spec.version_cmd.0, spec.version_cmd.1);
        compiler_id(&ver, &spec.flags, spec.header)
    });
    let file = format!("kernel.{}", spec.ext);
    let stats = run_jobs(
        &jobs,
        (spec.tag, spec.ptx_tag, spec.ext),
        compiler.as_deref(),
        cache.as_ref(),
        width,
        |worker, job, targets, has_ptx| {
            let wdir = dir.join(format!("w{worker}"));
            std::fs::write(wdir.join(&file), &job.text).unwrap();
            step(&wdir, &file, job, targets, has_ptx)
        },
    );
    println!(
        "{}: {} compiled ({} builds), {} cached, {} ptx-cached, {} retried -O3, {} failed",
        spec.ext,
        stats.compiled,
        stats.ptx_builds,
        stats.cached,
        stats.ptx_cached,
        stats.retried,
        stats.failed.len()
    );
    assert!(stats.failed.is_empty(), "{}", stats.failed.join("\n"));
}

/// Compiles planned texts with one command per job.
fn compile_cmd(
    spec: BackendSpec<'_>,
    keep: impl Fn(&str) -> bool,
    command: impl Fn(&str, &str) -> Vec<String> + Sync,
) {
    compile_all(spec, keep, |wdir, file, _, targets, _| {
        targets
            .iter()
            .map(|target| {
                let args = command(file, target);
                let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
                JobOutcome::plain(run(&args[0], &rest, wdir))
            })
            .collect()
    });
}

/// Words as owned arguments.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(String::from).collect()
}

/// nvcc emits PTX, then ptxas validates CUBIN at `-O1`.
fn compile_cuda(tag: &str, keep: impl Fn(&str) -> bool) {
    if !toolkit("cuda") {
        return;
    }
    let (_, listed) = run("nvcc", &["--list-gpu-arch"], Path::new("."));
    let known = |version: &str| {
        listed
            .lines()
            .any(|l| l.trim() == format!("compute_{version}"))
    };
    for platform in platforms(Backend::Cuda) {
        if keep(&platform.arch) && !known(platform.arch.trim_start_matches("sm_")) {
            println!("cuda {}: nvcc does not list it, skipped", platform.arch);
        }
    }
    let ptx_tag = format!("ptx-{}", tag.trim_start_matches("cu-"));
    let ptxas_flags = format!("{CUDA_PTXAS_FLAGS} --gpu-name sm_{{v}}{{a>={CUDA_SUFFIX_MIN}}}");
    let ptxas_id = compiler_id(&tool_version("ptxas", &["--version"]), &ptxas_flags, None);
    let spec = BackendSpec {
        backend: Backend::Cuda,
        tag,
        ptx_tag: Some(&ptx_tag),
        ext: "cu",
        each: true,
        group_cuda: true,
        version_cmd: ("nvcc", &["--version"]),
        flags: format!(
            "{CUDA_FLAGS} --gpu-architecture=sm_{{v}}{{a>={CUDA_SUFFIX_MIN}}} grouped | {ptxas_flags}"
        ),
        header: Some(&ptxas_id),
    };
    compile_all(
        spec,
        |a| keep(a) && known(a.trim_start_matches("sm_")),
        |wdir, file, job, targets, has_ptx| {
            let ptx_sm = cuda_sm(&job.target);
            let mut args = words(CUDA_FLAGS);
            args.extend([
                format!("--gpu-architecture={ptx_sm}"),
                "-o".into(),
                "kernel.ptx".into(),
                file.into(),
            ]);
            let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            let (ok, log) = run(&args[0], &rest, wdir);
            if !ok {
                return targets
                    .iter()
                    .map(|_| JobOutcome::plain((false, log.clone())))
                    .collect();
            }
            let ptx = std::fs::read_to_string(wdir.join("kernel.ptx")).unwrap();
            targets
                .iter()
                .map(|target| {
                    let sm = cuda_sm(target);
                    let pd = Some(ptx_digest(&ptxas_id, target, &ptx));
                    assemble_ptx(pd, has_ptx, |opt| {
                        run(
                            "ptxas",
                            &["--gpu-name", &sm, opt, "-o", "/dev/null", "kernel.ptx"],
                            wdir,
                        )
                    })
                })
                .collect()
        },
    );
}

fn sm_num(arch: &str) -> u32 {
    arch.trim_start_matches("sm_").parse().unwrap_or(0)
}

/// nvcc compiles pre-Hopper CUDA targets.
#[test]
fn cuda_sm8_kernels_compile() {
    compile_cuda("cu-sm8", |a| sm_num(a) < 90);
}

/// nvcc compiles Hopper and Blackwell CUDA targets.
#[test]
fn cuda_sm9_kernels_compile() {
    compile_cuda("cu-sm9", |a| sm_num(a) >= 90);
}

/// clang compiles each planned kernel as hiprtc would.
#[test]
fn rocm_kernels_compile() {
    if !toolkit("rocm") {
        return;
    }
    let spec = BackendSpec {
        backend: Backend::Rocm,
        tag: "hip",
        ptx_tag: None,
        ext: "hip",
        each: true,
        group_cuda: false,
        version_cmd: ("clang++", &["--version"]),
        flags: format!("{ROCM_FLAGS} -o /dev/null --offload-arch={{target}}"),
        header: Some(HIPRTC_H),
    };
    compile_cmd(
        spec,
        |_| true,
        |file, target| {
            let mut args = words(ROCM_FLAGS);
            args.extend(["-o".into(), "/dev/null".into()]);
            args.extend([format!("--offload-arch={target}"), file.into()]);
            args
        },
    );
}

/// The Metal compiler builds each planned kernel.
#[test]
fn metal_kernels_compile() {
    if !toolkit("metal") {
        return;
    }
    let spec = BackendSpec {
        backend: Backend::Metal,
        tag: "metal",
        ptx_tag: None,
        ext: "metal",
        each: false,
        group_cuda: false,
        version_cmd: ("xcrun", &["-sdk", "macosx", "metal", "--version"]),
        flags: METAL_FLAGS.into(),
        header: None,
    };
    compile_cmd(
        spec,
        |_| true,
        |file, _| {
            let mut args = words(METAL_FLAGS);
            args.push(file.into());
            args
        },
    );
}

#[test]
fn kernel_files_agree() {
    let rules = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../rules");
    let none = Vec::<String>::new();
    assert_eq!(tessera_registry::faults(), none);
    let mut registries = tessera_registry::REGISTRIES.iter();
    let forms = registries.find(|r| r.name == "FORMS").unwrap();
    assert!(forms.mode == "ByName" && (forms.keys)().iter().any(|k| k == "e4m3"));
    assert_eq!(tessera_lower::module::faults(), none);
    assert_eq!(tessera_lower::knob_faults(), none);
    for k in tessera_lower::KNOBS.iter() {
        assert_eq!(k.keys[0], format!("{}:{}", k.kernel, k.name));
    }
    assert_eq!(tessera_codegen::guards::bare_bounds_in(&rules), none);
    let split = ["cuda-kernels", "rocm-kernels", "metal-kernels"];
    assert_eq!(tessera_lower::module::orphans(&rules, &split), none);
    // Kernel texts go in backend crates. CUDA conv must move.
    let family = ["kernels", "linear", "attention"];
    let stray = tessera_lower::module::orphans(&rules, &family);
    assert_eq!(stray, ["attention/src/cuda_conv.cu"]);
}

fn make_job(target: &str, text: &str) -> CompileJob {
    CompileJob {
        text: text.into(),
        target: target.into(),
        extras: Vec::new(),
    }
}

fn check_arch_groups() {
    let set = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>();
    let sm8 = set(&["sm_75", "sm_80", "sm_86", "sm_89"]);
    let sm9 = set(&["sm_90", "sm_100", "sm_120"]);
    assert_eq!(
        cuda_arch_groups("#if defined(__CUDA_ARCH__)\nvoid k(){}\n#endif", &sm8, 12),
        vec![vec!["sm_75", "sm_80", "sm_86", "sm_89"]]
    );
    assert_eq!(
        cuda_arch_groups("#if __CUDA_ARCH__ >= 800\n#endif", &sm8, 12),
        vec![vec!["sm_75"], vec!["sm_80", "sm_86", "sm_89"]]
    );
    assert_eq!(
        cuda_arch_groups(
            "#if __CUDA_ARCH__ >= 800\n#if __CUDA_ARCH__ >= 890\n#endif\n#endif",
            &sm8,
            12
        ),
        vec![vec!["sm_75"], vec!["sm_80", "sm_86"], vec!["sm_89"]]
    );
    assert_eq!(
        cuda_arch_groups("#if __CUDA_ARCH__ >= 1200\n#endif", &sm9, 12),
        vec![vec!["sm_90", "sm_100"], vec!["sm_120"]]
    );
    assert_eq!(
        cuda_arch_groups("#if defined(__CUDA_ARCH_SPECIFIC__)\n#endif", &sm9, 12),
        vec![vec!["sm_90", "sm_100"], vec!["sm_120"]]
    );
    assert_eq!(
        cuda_arch_groups("#if __CUDA_ARCH__ == 900\n#endif", &sm9, 12),
        vec![vec!["sm_90"], vec!["sm_100", "sm_120"]]
    );
    assert_eq!(
        cuda_arch_groups("#include <cuda_fp16.h>\nvoid k(){}", &sm9, 12),
        vec![vec!["sm_90"], vec!["sm_100"], vec!["sm_120"]]
    );
    assert_eq!(
        cuda_arch_groups("int x = __CUDA_ARCH__ / 10;", &sm9, 12),
        vec![vec!["sm_90"], vec!["sm_100"], vec!["sm_120"]]
    );
    // Comments mentioning __CUDA_ARCH__ do not split groups.
    assert_eq!(
        cuda_arch_groups("// __CUDA_ARCH__ / 10\nvoid k(){}", &sm9, 12),
        vec![vec!["sm_90", "sm_100", "sm_120"]]
    );
}

fn jobs_for(pairs: &[(&str, &str)], fallback: usize) -> usize {
    resolve_jobs(
        |k| {
            pairs
                .iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| (*v).into())
        },
        fallback,
    )
}

#[test]
fn digest_tracks_inputs() {
    let vectors = [
        (
            &b""[..],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];
    for (input, want) in vectors {
        assert_eq!(sha256_hex(input), want);
    }
    let mut streamed = Sha256::new();
    for chunk in vectors[2].0.chunks(7) {
        streamed.update(chunk);
    }
    assert_eq!(streamed.finish_hex(), vectors[2].1);
    assert_ne!(sha256_parts(&[b"ab", b"c"]), sha256_parts(&[b"a", b"bc"]));

    let id = compiler_id("nvcc 13.0", CUDA_FLAGS, Some(HIPRTC_H));
    let header_plus = format!("{HIPRTC_H} ");
    for other in [
        compiler_id("nvcc 13.1", CUDA_FLAGS, Some(HIPRTC_H)),
        compiler_id("nvcc 13.0", METAL_FLAGS, Some(HIPRTC_H)),
        compiler_id("nvcc 13.0", CUDA_FLAGS, None),
        compiler_id("nvcc 13.0", CUDA_FLAGS, Some(&header_plus)),
    ] {
        assert_ne!(id, other);
    }
    let d = job_digest(&id, "sm_80", "__global__ void k() {}");
    assert_eq!(d, job_digest(&id, "sm_80", "__global__ void k() {}"));
    assert_ne!(d, job_digest(&id, "sm_90", "__global__ void k() {}"));
    assert_ne!(d, job_digest(&id, "sm_80", "__global__ void k() { }"));
    let p1 = "// Generated by NVVM\n.file 1 \"/a/k0.cu\"\n.version 8.5\nret;\n";
    let p2 = "// Other banner\n.file 1 \"/b/kernel.cu\"\n\n.version 8.5\nret;\n";
    assert_eq!(ptx_digest(&id, "sm_80", p1), ptx_digest(&id, "sm_80", p2));
    assert_ne!(ptx_digest(&id, "sm_80", p1), ptx_digest(&id, "sm_90", p1));
    assert_ne!(
        ptx_digest(&id, "sm_80", p1),
        ptx_digest(&id, "sm_80", "bra;\n")
    );
    check_arch_groups();
}

fn check_ptx_cache(path: &Path, v2: &str, ro: &CacheConfig, rw: &CacheConfig) {
    let ptx_id = compiler_id("ptxas 13", CUDA_PTXAS_FLAGS, None);
    let ptx_calls = AtomicUsize::new(0);
    let run_ptx = |src: &str, cfg: &CacheConfig, fail_o1: bool| {
        let batch = vec![make_job("sm_80", src)];
        run_jobs(
            &batch,
            ("cu-sm8", Some("ptx-sm8"), "cu"),
            Some(v2),
            Some(cfg),
            1,
            |_, _, targets, has_ptx| {
                targets
                    .iter()
                    .map(|t| {
                        let pd = Some(ptx_digest(&ptx_id, t, ".version 8.5\nret;\n"));
                        assemble_ptx(pd, has_ptx, |opt| {
                            ptx_calls.fetch_add(1, Ordering::Relaxed);
                            if fail_o1 && opt == "-O1" {
                                (false, "too many registers".into())
                            } else {
                                (true, String::new())
                            }
                        })
                    })
                    .collect()
            },
        )
    };
    let r1 = run_ptx("hdr v1", rw, true);
    assert_eq!(
        (
            r1.compiled,
            r1.cached,
            r1.ptx_cached,
            r1.retried,
            ptx_calls.load(Ordering::Relaxed)
        ),
        (1, 0, 0, 1, 2)
    );
    let r2 = run_ptx("hdr v2", ro, false);
    assert_eq!(
        (
            r2.compiled,
            r2.cached,
            r2.ptx_cached,
            r2.retried,
            ptx_calls.load(Ordering::Relaxed)
        ),
        (0, 0, 1, 0, 2)
    );
    let r3 = run_ptx("hdr v1", rw, false);
    assert_eq!((r3.compiled, r3.cached, r3.ptx_cached), (0, 1, 0));
    assert_eq!(read_cache(path)["ptx-sm8"].len(), 1);

    // Same-run PTX deduplication without external cache.
    let local_calls = AtomicUsize::new(0);
    let pair = vec![make_job("sm_80", "k1"), make_job("sm_80", "k2")];
    let r4 = run_jobs(
        &pair,
        ("cu-sm8", None, "cu"),
        None,
        None,
        1,
        |_, _, targets, has| {
            targets
                .iter()
                .map(|t| {
                    let pd = Some(ptx_digest(&ptx_id, t, ".version 8.5\nret;\n"));
                    assemble_ptx(pd, has, |_| {
                        local_calls.fetch_add(1, Ordering::Relaxed);
                        (true, String::new())
                    })
                })
                .collect()
        },
    );
    assert_eq!(
        (
            r4.compiled,
            r4.ptx_cached,
            local_calls.load(Ordering::Relaxed)
        ),
        (1, 1, 1)
    );

    // Grouped job compiles PTX once for multiple equivalent arches.
    let grouped = vec![CompileJob {
        text: "shared".into(),
        target: "sm_90".into(),
        extras: vec!["sm_100".into(), "sm_120".into()],
    }];
    let rg = run_jobs(
        &grouped,
        ("cu-sm9", Some("ptx-sm9"), "cu"),
        Some(v2),
        Some(ro),
        1,
        |_, job, targets, _| {
            assert_eq!(job.target, "sm_90");
            assert_eq!(targets, &["sm_90", "sm_100", "sm_120"]);
            targets
                .iter()
                .map(|_| JobOutcome::plain((true, String::new())))
                .collect()
        },
    );
    assert_eq!((rg.compiled, rg.ptx_builds), (3, 1));
}

fn run_step(
    list: &[CompileJob],
    tag: &str,
    id: &str,
    cfg: &CacheConfig,
    ok: bool,
) -> (usize, usize, usize, usize) {
    let calls = AtomicUsize::new(0);
    let res = run_jobs(
        list,
        (tag, None, "cu"),
        Some(id),
        Some(cfg),
        2,
        |_, _, targets, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            targets
                .iter()
                .map(|_| JobOutcome::plain((ok, if ok { String::new() } else { "err".into() })))
                .collect()
        },
    );
    (
        res.compiled,
        res.cached,
        res.failed.len(),
        calls.into_inner(),
    )
}

#[test]
fn cache_round_trip() {
    let dir = scratch(&format!("cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested").join("ok-digests.txt");
    let ro = CacheConfig {
        path: path.clone(),
        write: false,
    };
    let rw = CacheConfig {
        path: path.clone(),
        write: true,
    };
    let v1 = compiler_id("v1", CUDA_FLAGS, None);
    let jobs = vec![make_job("sm_80", "kernel a"), make_job("sm_86", "kernel b")];
    assert_eq!(run_step(&jobs, "cu-sm8", &v1, &rw, true), (2, 0, 0, 2));
    assert_eq!(run_step(&jobs, "cu-sm8", &v1, &ro, true), (0, 2, 0, 0));

    let before = std::fs::read_to_string(&path).unwrap();
    let mut edited = jobs.clone();
    edited[1].text.push('!');
    assert_eq!(run_step(&edited, "cu-sm8", &v1, &ro, true), (1, 1, 0, 1));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);

    let bad = vec![make_job("sm_80", "bad kernel")];
    assert_eq!(run_step(&bad, "cu-sm8", &v1, &rw, false), (0, 0, 1, 1));
    assert!(!known_digests(&read_cache(&path)).contains(&job_digest(&v1, "sm_80", "bad kernel")));

    let v2 = compiler_id("v2", CUDA_FLAGS, None);
    assert_eq!(run_step(&jobs[..1], "cu-sm8", &v2, &rw, true), (1, 0, 0, 1));
    assert_eq!(
        read_cache(&path)["cu-sm8"],
        BTreeSet::from([job_digest(&v2, "sm_80", "kernel a")])
    );
    check_ptx_cache(&path, &v2, &ro, &rw);

    std::thread::scope(|s| {
        for (tag, target) in [("cu-sm9", "sm_90"), ("hip", "gfx942"), ("metal", "m1")] {
            let (rw, id) = (&rw, &v2);
            s.spawn(move || {
                let batch = vec![make_job(target, &format!("kernel {tag}"))];
                let res = run_jobs(
                    &batch,
                    (tag, None, tag),
                    Some(id),
                    Some(rw),
                    1,
                    |_, _, targets, _| {
                        targets
                            .iter()
                            .map(|_| JobOutcome::plain((true, String::new())))
                            .collect()
                    },
                );
                assert_eq!((res.compiled, res.cached, res.failed.len()), (1, 0, 0));
            });
        }
    });
    let entries = read_cache(&path);
    for tag in ["cu-sm8", "cu-sm9", "hip", "metal"] {
        assert_eq!(entries.get(tag).map(BTreeSet::len), Some(1));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compile_jobs_order() {
    let all = [
        ("TESSERA_COMPILE_JOBS", "2"),
        ("CARGO_BUILD_JOBS", "4"),
        ("NEXTEST_TEST_THREADS", "8"),
    ];
    assert_eq!(jobs_for(&all, 16), 2);
    assert_eq!(jobs_for(&[("CARGO_BUILD_JOBS", " 4 "), all[2]], 16), 4);
    assert_eq!(jobs_for(&[("NEXTEST_TEST_THREADS", "3")], 16), 3);
    assert_eq!(
        jobs_for(
            &[
                ("TESSERA_COMPILE_JOBS", "0"),
                ("CARGO_BUILD_JOBS", ""),
                ("NEXTEST_TEST_THREADS", "num-cpus"),
            ],
            16
        ),
        16
    );
    assert_eq!(jobs_for(&[], 0), 1);
    assert!(parse_cache_config(None, Some("1")).is_none());
    assert!(parse_cache_config(Some("  "), Some("1")).is_none());
    assert!(!parse_cache_config(Some("a.txt"), None).unwrap().write);
    assert!(!parse_cache_config(Some("a.txt"), Some("0")).unwrap().write);
    assert!(parse_cache_config(Some("a.txt"), Some("1")).unwrap().write);
    assert!(
        parse_cache_config(Some("a.txt"), Some("true"))
            .unwrap()
            .write
    );
}
