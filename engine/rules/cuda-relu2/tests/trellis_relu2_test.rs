//! Tests for fused CUDA decode ReLU^2 MoE.

mod common;

use common::{R2Cfg, entry_of, ergo_moe_graph, l2, r2_device, r2_knobs, rel_l2, shard4};
use tessera_cuda_relu2::RELU2_COMMON;
use tessera_device::{Backend, flatten_local};
use tessera_graph::DimName::Rows;
use tessera_graph::{Graph, Op, Stage};
use tessera_graph_passes::MoeShard;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{Load, named};
use tessera_lower::{Arg, Compute, Device, Limits, Plan, Platform, Settings, Weight, lower};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::{cuda_runner, find_step, step_text};
use tessera_rule_cases::testing::{names, scope};
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const R2_DEC: &str = "picked_trellis_relu2_decode";
const K2: &str = "trellis_k2_mul1";
const K3: &str = "trellis_k3_mul1";
const UP: &str = "picked_trellis_r2_dec_up";
const DN: &str = "picked_trellis_r2_dec_down";
const GRP: &str = "picked_trellis_r2_pf_group";
const PF_UP: &str = "picked_trellis_r2_pf_up";
const GEN_BLK: &str = "R2_DEC_GEN_BLK";
const EVICT: &str = "R2_DEC_EVICT";
const B3_FS: [&str; 2] = ["trellis_k2p5_pmul1x_f16", "trellis_k2_pmul1x_f16"];

fn gpu_plat(arch: &str, name: &str, units: usize, bw: f64, mx8: bool) -> Platform {
    let lim = Limits {
        group_bytes: 48 << 10,
        dynamic_group_bytes: 99 << 10,
        ..Limits::assumed()
    };
    let mut p = Platform::host(lim);
    (p.backend, p.arch, p.name, p.units, p.bandwidth) =
        ("cuda".into(), arch.into(), name.into(), units, bw);
    p.row.as_mut().unwrap().mxfp8_tile = mx8.then_some([16, 8, 32]);
    p
}
fn gb10() -> Platform {
    gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true)
}
fn sm120() -> Platform {
    gpu_plat("sm_120", "NVIDIA RTX PRO 6000", 188, 1792e9, true)
}
fn k2_dev(p: &Platform, ranks: usize, rank: u32) -> Device {
    r2_device(p, [K2, K2], true, Compute::Bf16, ranks, rank)
}
fn r2d(p: &Platform, f: [&str; 2], b: bool) -> Device {
    r2_device(p, f, b, Compute::Bf16, 1, 0)
}
fn dev_k(p: &Platform, f: [&str; 2], k: &[(&str, u64)]) -> Device {
    let mut d = r2d(p, f, true);
    d.knobs = r2_knobs(R2_DEC, k);
    d
}
fn low(g: &Graph, r: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, r)], d).unwrap()
}
fn assert_dec_k2(plan: &Plan, sk: usize, [up, dn]: [&str; 2], tag: &str) {
    assert_eq!(find_step(plan, UP).kernel.sizes()[3], sk, "{tag}");
    let want = [up, dn].map(|e| format!("r2c_dec_{e}_k2_mul1"));
    assert_eq!([entry_of(plan, UP), entry_of(plan, DN)], want, "{tag}");
}
fn assert_dec_picked(plan: &Plan, grouped: Option<bool>, tag: &str) {
    let ns = names(plan);
    assert!(ns.contains(&UP) && ns.contains(&DN), "{tag}: {ns:?}");
    assert!(grouped.is_none_or(|g| ns.contains(&GRP) == g), "{tag}");
    let pre = |n: &&str| n.starts_with("picked_trellis_mma") || n.starts_with("picked_trellis_pre");
    assert!(!ns.iter().any(pre), "{tag}: {ns:?}");
}
fn assert_no_up(g: &Graph, dev: &Device, rows: &[u64]) {
    for &r in rows {
        assert!(!names(&low(g, r, dev)).contains(&UP));
    }
}
fn assert_entries(plan: &Plan, want: [&str; 2]) {
    assert_eq!([entry_of(plan, UP), entry_of(plan, DN)], want);
}
fn assert_over_prefill(g: &Graph, dev: &Device, rows_list: &[u64], tag: &str) {
    for &r in rows_list {
        let ns = names(&low(g, r, dev));
        assert!(!ns.contains(&UP) && ns.contains(&PF_UP), "{tag}/r={r}");
    }
}

#[test]
fn dec_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let (tp, ep) = (shard4(&base, MoeShard::Tp), shard4(&base, MoeShard::Ep));
    let s120 = gpu_plat("sm_120", "NVIDIA sm_120", 170, 1792e9, true);
    let tp_g: &[(u64, bool)] = &[(1, false), (4, true)];
    let tp_s: &[(u64, bool)] = &[(4, true), (8, true), (32, true), (72, true)];
    let specs = &[
        ("gb10", gb10(), &[289, 290, 512][..], tp_g),
        ("sm120", s120, &[73, 74, 191, 192][..], tp_s),
    ];
    let cases = [
        (1u64, false, 3usize, ["up", "dn1"]),
        (2, true, 3, ["up", "dn1"]),
        (4, true, 3, ["up", "dn1"]),
        (8, true, 3, ["up", "dn1"]),
        (32, true, 1, ["up2", "dn1"]),
        (72, true, 1, ["up2", "dn2"]),
    ];
    for (pn, plat, over, tp_rows) in specs {
        for (sn, rank) in [("ep-r0", 0u32), ("ep-r1", 1)] {
            let dev = k2_dev(plat, 4, rank);
            for (rows, grp, sk, want) in cases {
                let (tag, p) = (format!("{pn}/{sn}/r={rows}"), low(&ep, rows, &dev));
                assert_dec_picked(&p, Some(grp), &tag);
                assert_dec_k2(&p, sk, want, &tag);
                assert!(!matches!(rows, 2 | 4) || find_step(&p, GRP).kernel.sizes()[2] == 4);
                let ev = (rows <= 4).then_some("1");
                let bk = (rows <= 4 && *pn == "gb10").then_some("2");
                for s in [UP, DN] {
                    let defs = prefix_defs(&p, s);
                    assert_eq!(def_val(&defs, EVICT), ev, "{tag}/{s}");
                    assert_eq!(def_val(&defs, "R2_DEC_K2_BLK"), bk, "{tag}/{s}");
                }
            }
            if *pn == "gb10" {
                for r in [128u64, 256, 288] {
                    assert_dec_picked(&low(&ep, r, &dev), Some(true), &format!("{pn}/{sn}/r={r}"));
                }
            }
            assert_over_prefill(&ep, &dev, over, &format!("{pn}/{sn}"));
            let ex = r2_device(plat, [K2, K2], false, Compute::Exact, 4, rank);
            assert_no_up(&ep, &ex, &[1, 72]);
        }
        let tp_dev = k2_dev(plat, 4, 0);
        for &(r, grp) in *tp_rows {
            assert_dec_picked(&low(&tp, r, &tp_dev), Some(grp), &format!("{pn}/tp/{r}"));
        }
        assert_over_prefill(&tp, &tp_dev, over, &format!("{pn}/tp-r0"));
    }
    let k3_dev = r2_device(&gb10(), [K3; 2], true, Compute::Bf16, 4, 0);
    assert_over_prefill(&ep, &k3_dev, &[73, 74], "gb10/k3/ep-r0");
}
#[test]
fn dec_dual_up() {
    let (p, dev) = (gb10(), k2_dev(&gb10(), 1, 0));
    let g12 = ergo_moe_graph(R2Cfg::new(64, 8, 2048, 1536, true, true, false));
    let p12 = low(&g12, 4, &dev_k(&p, [K2; 2], &[("up_split_k", 1)]));
    assert!(names(&p12) == [GRP, UP, DN] && entry_of(&p12, UP) == "r2c_dec_up2_k2_mul1");
    let mut cfg = R2Cfg::small();
    cfg.with_tail = false;
    let g = ergo_moe_graph(cfg);
    let pg = low(&g, 16, &dev);
    assert!(names(&pg) == [GRP, UP, DN] && entry_of(&pg, UP) == "r2c_dec_up_k2_mul1");
    let p_no = low(&g, 16, &dev_k(&p, [K2; 2], &[("group_min_rows", 17)]));
    assert_eq!(names(&p_no), [UP, DN]);
}
#[test]
fn dec_ergo_split_k() {
    let ep = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Ep);
    let dev = k2_dev(&gb10(), 4, 0);
    for r in [5u64, 9, 16, 20, 24, 40, 64] {
        let (sk, w) = match r {
            ..40 => (3usize, ["up", "dn1"]),
            40 => (1, ["up2", "dn1"]),
            _ => (1, ["up2", "dn2"]),
        };
        let (p, tag) = (low(&ep, r, &dev), format!("gb10/r={r}"));
        assert_dec_picked(&p, Some(r > 1), &tag);
        assert_dec_k2(&p, sk, w, &tag);
    }
    for (h, f) in [(1024, 4096), (8192, 6144)] {
        let mut c = R2Cfg::ergo();
        (c.hidden, c.ffn) = (h, f);
        let p = low(&shard4(&ergo_moe_graph(c), MoeShard::Ep), 24, &dev);
        assert_eq!(find_step(&p, UP).kernel.sizes()[3], 1);
    }
}
#[test]
fn dec_format_guards() {
    let sm89 = gpu_plat("sm_89", "NVIDIA sm_89", 128, 1008e9, false);
    let plats = [("gb10", gb10()), ("sm89", sm89)];
    let (k4, p3, p4) = ("trellis_k4_mul1", "trellis_k3_pmcgx", "trellis_k4_pmcgx");
    let mut forms: Vec<_> = [K2, K3, k4, p3, p4, "trellis_k1p5_pmcgx"]
        .into_iter()
        .map(|f| (f, f))
        .collect();
    forms.push((K2, p3));
    for (si, so) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut c = R2Cfg::small();
        (c.signs_in, c.signs_out) = (si, so);
        let g = ergo_moe_graph(c);
        for &(uf, df) in &forms {
            for bf16 in [false, true] {
                for &(pn, ref plat) in &plats {
                    let tag = format!("{pn}/{uf}/{df}");
                    assert_dec_picked(&low(&g, 16, &r2d(plat, [uf, df], bf16)), Some(true), &tag);
                }
            }
        }
    }
    let plat = gb10();
    let mut cx = R2Cfg::small();
    cx.extra_relu_reader = true;
    let (gx, dev) = (ergo_moe_graph(cx), k2_dev(&plat, 1, 0));
    assert_no_up(&gx, &dev, &[1, 4, 32]);
    let g = ergo_moe_graph(R2Cfg::small());
    for (f, b) in [(K2, false), (K2, true), ("trellis_k1p5_pmcgx", true)] {
        assert_no_up(
            &g,
            &r2_device(&plat, [f; 2], b, Compute::Exact, 1, 0),
            &[1, 16],
        );
    }
    let kvs = [
        ("group_min_rows", 2),
        ("dual_ob_min_rows", 2),
        ("dual_up", 1),
        ("up_split_k", 1),
    ];
    let mut kd = dev_k(&plat, [K2; 2], &kvs);
    kd.knobs.set("picked_trellis_decode:max_rows", 1).unwrap();
    let kp = low(&g, 2, &kd);
    assert_dec_picked(&kp, Some(true), "knobs");
    assert_entries(&kp, ["r2c_dec_up2_k2_mul1", "r2c_dec_dn2_k2_mul1"]);
}
/// At 8 rows, only sm_120 hands K2 plain forms over.
#[test]
fn dec_k2_plain_handoff() {
    let g = ergo_moe_graph(R2Cfg::new(64, 2, 256, 256, true, true, true));
    let sm120 = gpu_plat("sm_120", "NVIDIA sm_120", 170, 1792e9, true);
    for (p, want) in [(sm120, "picked_trellis_decode"), (gb10(), R2_DEC)] {
        let dev = r2d(&p, ["trellis_k1p5_pmcgx"; 2], true);
        assert!(low(&g, 8, &dev).steps.iter().any(|s| s.rule == want));
    }
}
#[test]
fn dec_flatten_symbols() {
    let src = include_str!("../src/trellis_relu2/decode.cu");
    let dec = flatten_local(Backend::Cuda, "moe_relu2.kernel", src, &[RELU2_COMMON]);
    let fs = [
        "k2_mul1", "k3_mul1", "k4_mul1", "k3_pmcgx", "k4_pmcgx", "gen", "k2_gen",
    ];
    for k in ["up", "up2", "dn1", "dn2"] {
        for f in fs {
            assert!(dec.contains(&format!("r2c_dec_{k}_{f}")), "missing {k}_{f}");
        }
    }
}

type ParityCase = (usize, bool, &'static [(&'static str, u64)]);

fn prefix_defs(plan: &Plan, name: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in step_text(find_step(plan, name))
        .lines()
        .take_while(|l| l.starts_with("#define "))
    {
        let p: Vec<_> = line.split_whitespace().collect();
        assert_eq!(p.len(), 3, "unexpected define: {line}");
        let (k, v) = (p[1].to_string(), p[2].to_string());
        assert!(!out.iter().any(|(ek, _)| ek == &k), "dup {k}: {out:?}");
        out.push((k, v));
    }
    out
}
fn def_val<'a>(defs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    defs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}
fn step_flags(plan: &Plan, name: &str) -> u32 {
    match find_step(plan, name).launches()[0].args.last() {
        Some(Arg::Value(raw)) => u32::from_le_bytes(raw.as_slice().try_into().unwrap()),
        _ => panic!("expected flags arg on {name}"),
    }
}
fn pack_trellis(e: usize, k: usize, n: usize, k2: usize, r: &mut Noise) -> Vec<u8> {
    let raw: Vec<u8> = (0..(e * n * k * k2 / 16))
        .map(|_| (r.word() & 0xFF) as u8)
        .collect();
    trellis::packed(k, n, 0, &raw)
}
fn run_pair(
    plan: Plan,
    settings: &Settings,
    g: &Graph,
    ref_w: &[Tensor],
    packed: [(usize, &'static dyn Load, &[u8]); 2],
    inputs: &[Tensor],
) -> (Vec<f32>, Vec<f32>) {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in ref_w.iter().enumerate() {
        match packed.iter().find(|&&(idx, _, _)| idx == i) {
            Some(&(_, f, b)) => runner.load_weight(i as u32, &Weight::Packed(f, b.to_vec())),
            None => runner.load(i as u32, w.view()),
        }
        .unwrap();
    }
    let vs: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let (got, want) = (runner.run(&vs).unwrap(), run(g, ref_w, 0, inputs).unwrap());
    let f = |v: Vec<Tensor>| v[0].floats().unwrap().to_vec();
    (f(got), f(want))
}

fn run_dec_parity(form_name: &str, k2: usize, softcap: f32, bf16s: &[bool], cases: &[ParityCase]) {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let mut cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    cfg.softcap = softcap;
    let (g, form) = (ergo_moe_graph(cfg), named(form_name).unwrap());
    let (mut rng, e, h, f) = (Noise(23 + k2 as u64), 4usize, 256usize, 256usize);
    let rand = |sh: Vec<usize>, sc: f32, r: &mut Noise| {
        let v = (0..sh.iter().product()).map(|_| r.draw() * sc).collect();
        Tensor::f32(sh, v)
    };
    let us = if softcap > 0.0 { 1.6 } else { 0.4 };
    let ds = if softcap > 0.0 { 0.025 } else { 0.4 };
    let up_p = pack_trellis(e, h, f, k2, &mut rng);
    let dn_p = pack_trellis(e, f, h, k2, &mut rng);
    let ref_w = vec![
        rand(vec![h], 0.4, &mut rng),
        Tensor::f32(vec![e, f, h], form.unpack_all(&up_p)),
        rand(vec![e, h], 0.4, &mut rng),
        rand(vec![e, f], us, &mut rng),
        Tensor::f32(vec![e, h, f], form.unpack_all(&dn_p)),
        rand(vec![e, f], 0.4, &mut rng),
        rand(vec![e, h], ds, &mut rng),
        rand(vec![h], 0.4, &mut rng),
    ];
    let cm = (7 << 5) | (3 << 9);
    let pk = [(1, form, &up_p[..]), (4, form, &dn_p[..])];
    for &bf16 in bf16s {
        let base_dev = r2d(&plat, [form_name; 2], bf16);
        for &(rows, grp, ovs) in cases {
            let mut dev = base_dev.clone();
            ovs.iter().for_each(|&(k, v)| dev.knobs.set(k, v).unwrap());
            let plan = low(&g, rows as u64, &dev);
            let tag = format!("{form_name}/{bf16}/{rows}");
            assert_dec_picked(&plan, Some(grp), &tag);
            let m = [5 << 5, cm][usize::from(softcap > 0.0)];
            let wf = if bf16 { m } else { 0 };
            assert_eq!(step_flags(&plan, UP) & cm, wf, "{tag}/flags");
            let iv = (0..rows * 2).map(|i| (i % e) as u32).collect();
            let x = rand(vec![rows, h], 0.4, &mut rng);
            let ins = [x, Tensor::u32(vec![rows, 2], iv)];
            let (gf, wf) = run_pair(plan, &settings, &g, &ref_w, pk, &ins);
            let (cos, err) = (cosine_f32(&gf, &wf), max_abs_diff(&gf, &wf));
            let rl = rel_l2(&gf, &wf);
            let (lim, rlim) = if bf16 { (5e-2, 5e-2) } else { (5e-3, 1e-2) };
            assert!(
                cos > 0.999 && err < lim && l2(&wf) > 0.0 && rl < rlim,
                "{tag} {cos} {err} {rl}"
            );
        }
    }
}

#[test]
fn dec_cuda_parity() {
    const P_MR: &str = "picked_trellis_decode:max_rows";
    const R_GM: &str = "picked_trellis_relu2_decode:group_min_rows";
    const R_DO: &str = "picked_trellis_relu2_decode:dual_ob_min_rows";
    const R_DU: &str = "picked_trellis_relu2_decode:dual_up";
    const R_SK: &str = "picked_trellis_relu2_decode:up_split_k";
    let ungrp: &[_] = &[(R_GM, 17), (R_DO, 17), (R_SK, 2)];
    let k2_c = [
        (16, false, ungrp),
        (4, true, &[(P_MR, 1), (R_DU, 1)]),
        (16, true, &[]),
    ];
    run_dec_parity(K2, 4, 0.0, &[false, true], &k2_c);
    let p_c: [ParityCase; 3] = [
        (16, false, ungrp),
        (4, true, &[(P_MR, 1), (R_SK, 2), (R_DO, 17)]),
        (16, true, &[(P_MR, 1), (R_SK, 1), (R_DU, 1), (R_DO, 2)]),
    ];
    run_dec_parity("trellis_k2p5_pmul1x_f16", 5, 0.0, &[true], &p_c);
    let cap_c: [ParityCase; 3] = [(1, false, &[]), (4, true, &[]), (8, true, &[])];
    run_dec_parity("trellis_k2p5_pmul1x_f16", 5, 16.0, &[false, true], &cap_c);
    let dual: &[_] = &[(R_DU, 1), (R_DO, 1)];
    for (f, k2) in [
        ("trellis_k2_mul1_f16", 4),
        ("trellis_k3_mul1_f16", 6),
        ("trellis_k4_mul1_f16", 8),
        ("trellis_k5_mul1_f16", 10),
        ("trellis_k6_mul1_f16", 12),
    ] {
        run_dec_parity(f, k2, 0.0, &[true], &[(16, true, &[]), (16, true, dual)]);
    }
}

#[test]
fn dec_mul1_f16_metadata() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10());
    let sm75 = Platform::preset("cuda", "sm_75").unwrap();
    let dual_k = &[
        ("dual_up", 1),
        ("dual_ob_min_rows", 1),
        ("gen_min_blocks", 3),
    ];
    let chk_smem = |p: &Plan, n: &str, w: usize| {
        let k = &find_step(p, n).kernel;
        assert!(k.needs().group_bytes == w && k.load(0).unwrap().group_bytes == w as f64);
    };
    let blk = |p: &Plan, n: &str| def_val(&prefix_defs(p, n), GEN_BLK).map(str::to_string);
    let specs = [
        ("trellis_k2_mul1_f16", 4u32, 12_288usize, 24_576usize),
        ("trellis_k3_mul1_f16", 6, 16_384, 32_768),
        ("trellis_k4_mul1_f16", 8, 20_480, 20_480),
        ("trellis_k5_mul1_f16", 10, 24_576, 24_576),
        ("trellis_k6_mul1_f16", 12, 28_672, 28_672),
    ];
    for (form, k2, single, dual) in specs {
        let p = low(&g, 16, &r2d(&plat, [form; 2], true));
        assert_dec_picked(&p, Some(true), form);
        assert_entries(&p, ["r2c_dec_up_k2_gen", "r2c_dec_dn1_k2_gen"]);
        let k2s = k2.to_string();
        for (n, kind) in [(UP, "1"), (DN, "2")] {
            let d = prefix_defs(&p, n);
            for (k, v) in [
                ("R2_ONLY_K2", k2s.as_str()),
                ("R2_ONLY_BOOK", "5"),
                ("R2_ONLY_K2_GEN", "1"),
                ("R2_ONLY_KIND", kind),
            ] {
                assert_eq!(def_val(&d, k), Some(v), "{form}/{n}/{k}");
            }
            chk_smem(&p, n, single);
        }
        let p2 = low(&g, 16, &dev_k(&plat, [form; 2], dual_k));
        assert_entries(&p2, ["r2c_dec_up2_k2_gen", "r2c_dec_dn2_k2_gen"]);
        for (n, kind) in [(UP, "4"), (DN, "3")] {
            chk_smem(&p2, n, dual);
            let d = prefix_defs(&p2, n);
            assert!(def_val(&d, GEN_BLK) == Some("3") && def_val(&d, "R2_ONLY_KIND") == Some(kind));
        }
        let ws = if k2 <= 8 { "3" } else { "2" };
        let wd = if k2 == 8 { "3" } else { "2" };
        for (ks, w) in [(&[("gen_min_blocks", 3)][..], ws), (dual_k, wd)] {
            let p = low(&g, 16, &dev_k(&sm75, [form; 2], ks));
            assert!(blk(&p, UP).as_deref() == Some(w) && blk(&p, DN).as_deref() == Some(w));
        }
        if matches!(k2, 4 | 6) {
            let ks = &[("dual_up", 1), ("up_split_k", 2), ("gen_min_blocks", 3)];
            let pu = low(&g, 16, &dev_k(&sm75, [form; 2], ks));
            assert!(entry_of(&pu, UP) == "r2c_dec_up_k2_gen");
            assert_eq!(blk(&pu, UP).as_deref(), Some("3"));
        }
    }
}
#[test]
fn dec_shard_fallback_zeros() {
    let ep = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Ep);
    let mut dev = k2_dev(&gb10(), 4, 0);
    dev.knobs.set("rms_gather_mix:min_rows", 128).unwrap();
    dev.knobs.set("rms_scale_mix:max_rows", 1).unwrap();
    let p = low(&ep, 16, &dev);
    assert!(names(&p).contains(&"block_rms") && step_flags(&p, DN) & (1 << 4) == 0);
}
#[test]
fn dec_ergo_knobs() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10());
    let inspect = |form: &str, spec: &str| {
        let mut dev = r2d(&plat, [form; 2], true);
        if !spec.is_empty() {
            dev.knobs.parse(&format!("{R2_DEC}:{spec}")).unwrap();
        }
        let p = low(&g, 16, &dev);
        [UP, DN].map(|n| {
            let k = find_step(&p, n).kernel.load_key().unwrap();
            (prefix_defs(&p, n), k, step_flags(&p, n))
        })
    };
    let def_k2 = inspect(K2, "");
    for (defs, _, _) in &def_k2 {
        for m in [EVICT, "R2_DEC_K2_BLK", "R2_DEC_K3_BLK", GEN_BLK] {
            assert_eq!(def_val(defs, m), None, "{m}");
        }
    }
    let ev0 = inspect(K2, "evict=0");
    let (bm4, bm8) = (inspect(K2, "bm=4"), inspect(K2, "bm=8"));
    assert!(def_val(&ev0[0].0, EVICT) == Some("0") && ev0[0].1 != def_k2[0].1);
    assert!(def_val(&ev0[1].0, EVICT) == Some("0") && ev0[1].1 != def_k2[1].1);
    assert!(bm4[0].2 & (1 << 8) != 0 && bm8[0].2 & (1 << 8) == 0 && bm4[0].1 != bm8[0].1);
    for (f, sp, k, v, both) in [
        (K2, "k2_min_blocks=4", "R2_DEC_K2_BLK", "4", true),
        (K3, "k3_min_blocks=4", "R2_DEC_K3_BLK", "4", false),
        ("trellis_k4_mul1", "gen_min_blocks=3", GEN_BLK, "3", false),
        ("trellis_k1p5_pmcgx", "gen_min_blocks=3", GEN_BLK, "3", true),
    ] {
        let (def, got) = (inspect(f, ""), inspect(f, sp));
        let ok = def_val(&def[0].0, k).is_none() && def_val(&got[0].0, k) == Some(v);
        assert!(ok && got[0].1 != def[0].1 && (!both || def_val(&got[1].0, k) == Some(v)));
    }
    let dev = k2_dev(&plat, 1, 0);
    scope::off(g, 16, 32, &dev, &format!("{R2_DEC}:max_rows=1"), "");
}
#[test]
fn dec_k2_defers_small() {
    let tp = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Tp);
    let mut dev = r2_device(&sm120(), B3_FS, true, Compute::Bf16, 4, 0);
    for r in [1, 4, 8] {
        let ns = names(&low(&tp, r, &dev));
        assert!(ns.contains(&"picked_trellis_dec_fc1") && ns.contains(&"picked_trellis_dec_down"));
    }
    assert_dec_picked(&low(&tp, 16, &dev), Some(true), "r16");
    dev.knobs.set("picked_trellis_decode:max_rows", 1).unwrap();
    assert_dec_picked(&low(&tp, 4, &dev), Some(true), "ov");
}
#[test]
fn dec_softcap_k2_sm120() {
    let mut cfg = R2Cfg::ergo();
    cfg.softcap = 16.0;
    let tp = shard4(&ergo_moe_graph(cfg), MoeShard::Tp);
    let plain = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Tp);
    let dev = r2_device(&sm120(), B3_FS, true, Compute::Bf16, 4, 0);
    let cap_s = 16.0f32.to_bits().to_string();
    let check = |plan: &Plan, ev: Option<&str>, blk: &str, tag: &str| {
        for s in [UP, DN] {
            let d = prefix_defs(plan, s);
            let want_c = (s == UP).then_some(cap_s.as_str());
            assert_eq!(def_val(&d, EVICT), ev, "{tag}/{s}: {d:?}");
            assert_eq!(def_val(&d, GEN_BLK), Some(blk), "{tag}/{s}: {d:?}");
            assert_eq!(def_val(&d, "R2_CLAMP_BITS"), want_c, "{tag}/{s}");
        }
    };
    let cm = (7 << 5) | (3 << 9);
    let want = ["r2c_dec_up_k2_gen", "r2c_dec_dn1_k2_gen"];
    for r in [1u64, 4, 8] {
        let (plan, tag) = (low(&tp, r, &dev), format!("sm120/cap/r={r}"));
        assert_dec_picked(&plan, Some(r > 1), &tag);
        assert_entries(&plan, want);
        check(&plan, (r <= 4).then_some("1"), "3", &tag);
        assert_eq!(step_flags(&plan, UP) & cm, cm, "{tag}/flags");
    }
    assert_eq!(step_flags(&low(&plain, 16, &dev), UP) & cm, 5 << 5);
    assert_eq!(step_flags(&low(&tp, 512, &dev), PF_UP) & cm, cm);
    for (knobs, ev, blk) in [
        (&[("evict", 0), ("gen_min_blocks", 2)][..], Some("0"), "2"),
        (&[("evict", 0)][..], Some("0"), "3"),
        (&[("gen_min_blocks", 2)][..], Some("1"), "2"),
    ] {
        let mut ov = dev.clone();
        ov.knobs = r2_knobs(R2_DEC, knobs);
        let plan = low(&tp, 4, &ov);
        assert_dec_picked(&plan, Some(true), "sm120/cap/ov");
        check(&plan, ev, blk, "ov");
    }
}
#[test]
fn dec_softcap_bf16_parity() {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let (e, h, f, mut rng) = (4usize, 256usize, 256usize, Noise(91));
    let [uf, df] = B3_FS.map(|n| named(n).unwrap());
    let up_p = pack_trellis(e, h, f, 5, &mut rng);
    let dn_p = pack_trellis(e, f, h, 4, &mut rng);
    let (up_w, dn_w) = (uf.unpack_all(&up_p), df.unpack_all(&dn_p));
    let rbf16 = |x: f32| {
        let b = x.to_bits();
        f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    };
    let wht = |v: &mut [f32]| {
        let inv = (128.0f32).sqrt().recip();
        for blk in v.as_chunks_mut::<128>().0 {
            for s in 0..7 {
                let st = 1usize << s;
                for i in (0..128).filter(|i| i & st == 0) {
                    (blk[i], blk[i + st]) = (blk[i] + blk[i + st], blk[i] - blk[i + st]);
                }
            }
            blk.iter_mut().for_each(|x| *x *= inv);
        }
    };
    let x_v: Vec<f32> = (0..h).map(|_| rbf16(rng.draw() * 0.4)).collect();
    let mut x_rot = x_v.clone();
    wht(&mut x_rot);
    let uvs: Vec<Vec<f32>> = (0..2)
        .map(|ex| {
            let mut uv: Vec<f32> = (0..f)
                .map(|o| (0..h).map(|i| up_w[(ex * f + o) * h + i] * x_rot[i]).sum())
                .collect();
            wht(&mut uv);
            uv
        })
        .collect();
    let mut ref_w = vec![
        Tensor::f32(vec![e, f, h], up_w),
        Tensor::f32(vec![e, h], vec![1.0; e * h]),
        Tensor::f32(vec![e, f], vec![0.0; e * f]),
        Tensor::f32(vec![e, h, f], dn_w),
        Tensor::f32(vec![e, f], vec![1.0; e * f]),
        Tensor::f32(vec![e, h], vec![0.005; e * h]),
    ];
    let pk = [(0, uf, &up_p[..]), (3, df, &dn_p[..])];
    let cm = (7 << 5) | (3 << 9);
    for (cap, up_v, r2) in [
        (16.0f32, 12.625f32, false),
        (12.0, 21.375, true),
        (10.0, 3.0, true),
    ] {
        let mut cfg = R2Cfg::new(4, 2, 256, 256, false, false, false);
        cfg.softcap = cap;
        let (g, mut sv) = (ergo_moe_graph(cfg), vec![0.0f32; e * f]);
        for (ex, uv) in uvs.iter().enumerate() {
            for (o, &v) in uv.iter().enumerate().filter(|(_, v)| v.abs() > 0.2) {
                sv[ex * f + o] = up_v / v;
            }
        }
        ref_w[2] = Tensor::f32(vec![e, f], sv);
        let v0 = rbf16(up_v);
        let sc = rbf16(rbf16(rbf16(v0 * (1.0f32 / cap)).tanh()) * cap).max(0.0);
        let vf = (cap * (v0 * (1.0f32 / cap)).tanh()).max(0.0);
        let (sq_t, sq_f) = (rbf16(sc * sc), vf * vf);
        let sq_b = rbf16(if r2 { rbf16(vf).powi(2) } else { vf * vf });
        assert!((sq_t - sq_b).abs() > 1e-3, "cap={cap}");
        for pf in [false, true] {
            let (rows, mut dev) = (if pf { 64 } else { 1 }, r2d(&plat, B3_FS, true));
            if pf {
                dev = dev.without(UP).without(DN);
            }
            let (plan, step) = (low(&g, rows as u64, &dev), if pf { PF_UP } else { UP });
            if pf {
                assert!(names(&plan).contains(&step), "cap={cap} pf");
            } else {
                assert_dec_picked(&plan, Some(false), "typed_ref");
            }
            assert_eq!(step_flags(&plan, step) & cm, cm);
            let xv = Tensor::f32(vec![rows, h], x_v.repeat(rows));
            let iv = Tensor::u32(vec![rows, 2], [0u32, 1].repeat(rows));
            let (gf, wf) = run_pair(plan, &settings, &g, &ref_w, pk, &[xv, iv]);
            let (st, sb) = (sq_t / sq_f, sq_b / sq_f);
            let (t, b): (Vec<_>, Vec<_>) = wf.iter().map(|&v| (v * st, v * sb)).unzip();
            let (et, eb) = (rel_l2(&gf, &t), rel_l2(&gf, &b));
            assert!(et < 4e-3 && et * 2.0 < eb, "cap={cap} pf={pf} {et} {eb}");
        }
    }
}

#[test]
fn dec_softcap_noncanon_decline() {
    let mut cfg = R2Cfg::new(4, 2, 256, 256, false, false, false);
    cfg.softcap = 9.6;
    let canon = ergo_moe_graph(cfg);
    let mut non = canon.clone();
    let mut hit = 0;
    for n in &mut non.nodes {
        if let Op::Row(r) = &mut n.op {
            for st in &mut r.0 {
                if let Stage::Scale(v) = st
                    && (*v * 9.6 - 1.0).abs() <= 1e-5
                {
                    (*v, hit) = (0.104167, hit + 1);
                }
            }
        }
    }
    assert_eq!(hit, 1);
    for (pf, rows, step) in [(false, 1, UP), (true, 64, PF_UP)] {
        let mut dev = r2d(&sm120(), B3_FS, true);
        if pf {
            dev = dev.without(UP).without(DN);
        }
        assert!(names(&low(&canon, rows, &dev)).contains(&step));
        assert!(!names(&low(&non, rows, &dev)).contains(&step));
    }
}
