//! Intel QSA plan and compile gates.

use std::path::Path;
use std::process::Command;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{
    Act, DType, Dim, DimName, EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_lower::form::BF16_FORM;
use tessera_lower::kept;
use tessera_lower::{Device, Pins, Plan, Source, lower};
use tessera_trace::Model;

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

fn qsa_graph() -> Graph {
    let h_dim = DimName::named("heads");
    let d_dim = DimName::named("dim");
    let b_dim = DimName::named("block");
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 2048),
        Dim::bounded(Context, 57_344),
        Dim::fixed(h_dim, 4),
        Dim::fixed(d_dim, 128),
        Dim::fixed(b_dim, 32),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([d_dim], DType::F32),
    );
    let [qi, kr, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(
                Role::Tokens,
                TensorType::new([Rows, h_dim, d_dim], DType::F32),
            ),
            port(Role::Tokens, TensorType::new([Rows, d_dim], DType::F32)),
            port(Role::Slots, TensorType::new([Rows], DType::U32)),
            port(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let by = [&slots, &pos];
    let kr_all = kr.append(
        &m.kept(TensorType::new([Seqs, Context, d_dim], DType::F32)),
        by,
    );
    let bk = m.kept(TensorType::new([Seqs, Context, b_dim], DType::F32));
    let cfg = Qsa {
        compress: 4,
        budget: 2048,
        rotary: 0,
        theta: 10_000.0,
        eps: 1e-6,
        ragged: true,
        mrope: None,
        block_cache: Some(1),
    };
    let q = qi.act(Act::Relu);
    let picked = m.qsa_rows_mrope_cached(cfg, [&q, &kr_all, &kn], by, None, &bk);
    m.finish([(Role::Keys, &picked)])
}

fn device(plat: &Platform, knob: &str) -> Device {
    let pins = Pins {
        weights: BF16_FORM,
        activations: BF16_FORM,
        kept: BF16_FORM,
        outputs: BF16_FORM,
        ..Pins::all(BF16_FORM)
    };
    let mut dev = Device::default().on(plat.clone()).pinned(pins);
    dev.kept = &kept::PAGED16;
    if !knob.is_empty() {
        dev.knobs.parse(knob).unwrap();
    }
    dev
}

fn entries(plan: &Plan) -> Vec<(String, String, String)> {
    plan.steps
        .iter()
        .map(|s| {
            (
                s.rule.to_string(),
                s.kernel.name().to_string(),
                s.kernel.entry().to_string(),
            )
        })
        .collect()
}

fn has(es: &[(String, String, String)], name: &str) -> bool {
    es.iter().any(|(_, n, _)| n == name)
}

fn lower_plan(g: &Graph, dev: &Device) -> Plan {
    let sizes = [(Seqs, 2u64), (Rows, 2048), (Context, 57_344)];
    lower(g, 0, &sizes, dev).unwrap()
}

/// Chip knob, kill switch and fallback plan gate.
#[allow(clippy::disallowed_methods)]
pub fn plan_gate() {
    let g = qsa_graph();
    let plat = Platform::preset("intel", "0xe223").expect("0xe223 preset");
    let plan = lower_plan(&g, &device(&plat, ""));
    let es = entries(&plan);
    assert!(
        es.iter()
            .any(|(r, n, e)| r == "qsa_intel_xmx" && n == "qsa_intel_score" && e == "qs_score_t"),
        "{es:?}"
    );
    assert!(
        es.iter().any(|(r, n, e)| r == "qsa_intel_xmx"
            && n == "qsa_intel_select"
            && e == "qs_select_512"),
        "{es:?}"
    );
    assert!(es.iter().any(|(_, _, e)| e == "qk_keys"), "{es:?}");
    for gone in ["qsa_score", "qsa_top", "qsa_expand"] {
        assert!(!has(&es, gone), "{gone} still present: {es:?}");
    }
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "qsa_intel_score")
        .unwrap();
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("expected fixed score source");
    };
    let src = text[Backend::Intel];
    assert!(
        src.starts_with("#define QS_V2 1u\n#define QS_V2_XMX 1u\n"),
        "{}",
        &src[..80]
    );

    let off = entries(&lower_plan(
        &g,
        &device(&plat, "qsa_intel:on=0,chip=0xe223"),
    ));
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var("TESSERA_DISABLE_QSA_INTEL", "1") };
    let base = entries(&lower_plan(&g, &device(&plat, "")));
    unsafe { std::env::remove_var("TESSERA_DISABLE_QSA_INTEL") };
    assert_eq!(off, base);
    assert!(has(&base, "qsa_score") && has(&base, "qsa_top") && has(&base, "qsa_expand"));
    assert!(!has(&base, "qsa_intel_score") && !has(&base, "qsa_intel_select"));

    let mut other = plat.clone();
    other.arch = "0xe20b".into();
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var("TESSERA_DISABLE_QSA_INTEL", "1") };
    let base_other = entries(&lower_plan(&g, &device(&other, "")));
    unsafe { std::env::remove_var("TESSERA_DISABLE_QSA_INTEL") };
    let got_other = entries(&lower_plan(&g, &device(&other, "")));
    assert_eq!(got_other, base_other);
    assert!(!has(&got_other, "qsa_intel_score"));

    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var("TESSERA_DISABLE_QSA_INTEL", "0") };
    let zero = entries(&lower_plan(&g, &device(&plat, "")));
    unsafe { std::env::remove_var("TESSERA_DISABLE_QSA_INTEL") };
    assert!(has(&zero, "qsa_intel_score"));
}

fn ze_info(bin: &std::path::Path) -> Option<String> {
    let elf = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(bin)
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&elf.stdout).to_string())
}

/// Offline B70 compile of both new entries, zero spills.
pub fn compile_gate() {
    let g = qsa_graph();
    let plat = Platform::preset("intel", "0xe223").expect("0xe223 preset");
    let plan = lower_plan(&g, &device(&plat, ""));
    for name in ["qsa_intel_score", "qsa_intel_select"] {
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("expected fixed source for {name}");
        };
        let entry = step.kernel.entry().to_string();
        let dir = Path::new("/tmp").join(format!("tessera-qsa-ze-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cl = dir.join("kernel.cl");
        std::fs::write(&cl, text[Backend::Intel]).unwrap();
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let Ok(run) = Command::new("ocloc")
            .args(["compile", "-file"])
            .arg(&cl)
            .args(["-device", "bmg", "-out_dir"])
            .arg(&out)
            .args(["-options", ""])
            .output()
        else {
            eprintln!("ocloc unavailable, skipping {name}");
            return;
        };
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(
            !log.contains("Build failed"),
            "{name}: ocloc failed:\n{log}"
        );
        for line in log.lines() {
            let benign = line.contains("RetryManager");
            assert!(
                benign || (!line.contains("warning:") && !line.contains("error:")),
                "{name}: ocloc diagnostic:\n{log}"
            );
        }
        let bin = std::fs::read_dir(&out)
            .expect("out dir")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "bin"))
            .unwrap_or_else(|| panic!("{name}: missing device binary:\n{log}"));
        let Some(info) = ze_info(&bin) else {
            eprintln!("readelf unavailable, skipping spill check of {name}");
            return;
        };
        assert!(
            !info.contains("spill_size:")
                && !info.to_lowercase().contains("scratch")
                && !info.contains("private_mem_size:"),
            "{name}: spills found:\n{info}"
        );
        assert!(
            info.contains(&entry),
            "{name}: missing entry {entry} in ze_info:\n{info}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
