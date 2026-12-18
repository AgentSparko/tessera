use super::indexer::{check_rocm_indexer, rocm_indexer_source};
use tessera_device::Backend;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Graph, Mask};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_lower::{Device, Draft, Limits, LowerPlatform, Pins, Source, Tree, Wants, lower};
use tessera_rule_cases::testing::indexer::indexer_parity;
use tessera_rule_cases::testing::tuned;
use tessera_testkit::graphs::{Lightning, lightning};

fn idx_graph(heads: u64, max_rows: u64, (seqs, context): (u64, u64)) -> Graph {
    let mask = Some(Mask::Causal);
    let (max_rows, dim) = (Some(max_rows), 128);
    lightning(&Lightning {
        seqs,
        context,
        max_rows,
        heads,
        dim,
        mask,
    })
}

fn idx_drafts(g: &Graph, dev: &Device, rows: u64) -> Result<Vec<Draft>, String> {
    let sizes = [(Rows, rows), (Seqs, 2), (Context, 4096)];
    let (pins, div) = (&dev.pins, &dev.division());
    let mut t = Tree::upto(g, 0, Wants::ALL, &sizes, &[], pins, dev.kept, div, 0).unwrap();
    t.knobs = dev.knobs.clone();
    t.chip.clone_from(&dev.platform.arch);
    check_rocm_indexer(&t, t.outputs[0].0).unwrap()
}

fn kept_on(form: &'static dyn Load, p: &LowerPlatform) -> Device {
    Device::default()
        .pinned(Pins::default().kept(form))
        .on(p.clone())
}

#[test]
fn rocm_indexer_plan() {
    for tag in ["fp8", "bf16", "f32"] {
        assert!(rocm_indexer_source().contains(&format!("ROCM_IDX_FMT_SUITE({tag},")));
    }
    let mk = |arch: &str, lanes: usize| {
        let mut lim = Limits::assumed();
        (lim.lanes, lim.group_bytes, lim.group_threads, lim.compiler) = (lanes, 65536, 1024, true);
        let mut p = LowerPlatform::host(lim);
        (p.name, p.backend, p.arch, p.units, p.bandwidth) =
            (arch.into(), "rocm".into(), arch.into(), 40, 256e9);
        p
    };
    let (p1151, p942) = (mk("gfx1151", 32), mk("gfx942", 64));
    let (bf, fp, f3) = (BF16_FORM, FP8_FORM, F32_FORM);
    let g4 = idx_graph(4, 8, (2, 4096));
    let d1151 = kept_on(bf, &p1151);
    assert!(idx_drafts(&g4, &d1151, 1).is_err());
    for (h, r, kv, w) in [
        (4u64, 1u64, bf, "row_bf16"),
        (4, 16, bf, "qt4_bf16"),
        (8, 8, fp, "qt8_fp8"),
        (32, 4, f3, "qt32_f32"),
        (64, 1, bf, "wide_bf16"),
    ] {
        let g = idx_graph(h, r.max(8), (2, 4096));
        let dev = tuned(&kept_on(kv, &p1151), &["rocm_indexer:min_rows=1"]);
        let d = idx_drafts(&g, &dev, r).unwrap();
        assert_eq!(d[0].kernel.source().entry(), format!("rocm_idx_{w}"));
        assert!(d[0].kernel.needs().fits(&p1151) && !d[0].kernel.needs().fits(&p942));
    }
    let plan = lower(
        &g4,
        0,
        &[(Rows, 4), (Seqs, 2), (Context, 512)],
        &kept_on(bf, &p942),
    );
    let steps = &plan.unwrap().steps;
    assert!(steps.iter().all(|s| s.rule != "rocm_indexer"));
    assert!(steps.iter().any(|s| s.rule == "indexer"));
    let kdev = tuned(&d1151, &["rocm_indexer:qt_waves_per_eu=4"]);
    let dk = idx_drafts(&g4, &kdev, 8).unwrap();
    let Source::Fixed { text, .. } = dk[0].kernel.source() else {
        panic!()
    };
    assert!(text[Backend::Rocm].contains("#define ROCM_IDX_QT_WAVES 4"));
}

#[test]
fn rocm_indexer_parity() {
    let sl19: &[u32] = &[0, 0, 1, 0, 2, 1, 2, 0, 0, 1, 2, 2, 0, 1, 1, 2, 0, 2, 1];
    let p19: &[u32] = &[
        72, 73, 48, 74, 121, 49, 122, 75, 76, 50, 123, 124, 77, 51, 52, 125, 78, 126, 53,
    ];
    let (bf, fp, f3) = (BF16_FORM, FP8_FORM, F32_FORM);
    let tgt = (
        Backend::Rocm,
        "rocm_indexer",
        &["rocm_indexer:min_rows=1", "rocm_indexer:qt_tile_keys=64"][..],
    );
    for (h, io, kv, wd, wq, tol) in [
        (4u64, bf, bf, "row_bf16", "qt4_bf16", 0.08f32),
        (4, f3, fp, "row_fp8", "qt4_fp8", 0.35),
        (8, bf, f3, "row_f32", "qt8_f32", 0.08),
        (32, bf, fp, "wide_fp8", "qt32_fp8", 0.35),
        (64, f3, bf, "wide_bf16", "wide_bf16", 0.08),
    ] {
        let pins = Pins::default().kept(kv).activations(io).outputs(io);
        let (ed, eq) = (format!("rocm_idx_{wd}"), format!("rocm_idx_{wq}"));
        let cases = [
            ("dec1", &[2u32][..], &[120u32][..], ed.as_str(), tol),
            ("qt19", sl19, p19, eq.as_str(), tol),
        ];
        let g = idx_graph(h, 24, (3, 384));
        indexer_parity(&g, tgt, (h, 384), pins, &[72, 48, 120], &cases);
    }
}
