//! Pattern matchers for SiTU gate+up and unscaled down+residual sites.

use crate::kit::form_bf16;
use tessera_composites::{Named, Tap};
use tessera_graph::{Op, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{T, Term, Tree};

use super::{MAX_SITU_M, WeightKind, check_situ_bounds};

pub(super) struct SituSite {
    pub x: T,
    pub w_gate: T,
    pub w_up: T,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub kind: WeightKind,
    /// Bits: 0=x, 1=y, 2=gate, 3=up, 4=half bf16, 5=split half.
    pub io_flags: u32,
    pub g_inv: f32,
    pub g_half: f32,
    pub u_inv: f32,
    pub u_cap: f32,
    pub form: &'static dyn Stored,
}

pub(super) struct DownAddSite {
    pub x: T,
    pub w: T,
    pub res: T,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub io_flags: u32,
    pub form: &'static dyn Stored,
}

/// `situ` bodies: times half as one scale, then as two.
pub const SITU_BODIES: [u64; 2] = [0x1bc6_be1c_7e5c_64f4, 0x05d0_5d69_50b7_fe70];
/// `situ_plain` bodies, in the same order.
pub const PLAIN_BODIES: [u64; 2] = [0x138c_7df1_0d03_b5b7, 0xdc66_ba9a_cc8b_7a94];

tessera_composites::want! {
    /// The SiTU gate times a soft-capped up.
    const SITU = "shared_swiglu_cuda" reads "situ" {
        inputs: ["x", "gate", "up"],
        outputs: ["y"],
        values: ["g_inv", "g_half", "u_inv", "u_cap"],
        taps: ["gate", "up", "half", "cap"],
        bodies: [SITU_BODIES[0], SITU_BODIES[1]],
    }
}

tessera_composites::want! {
    /// The SiTU gate times an uncapped up.
    const PLAIN = "shared_swiglu_cuda" reads "situ_plain" {
        inputs: ["x", "gate", "up"],
        outputs: ["y"],
        values: ["g_inv", "g_half"],
        taps: ["gate", "up", "half"],
        source: "kimi_k31_plain",
        bodies: [PLAIN_BODIES[0], PLAIN_BODIES[1]],
    }
}

/// One SiTU composite, capped or plain.
struct Found {
    ports: [T; 3],
    /// `g_inv`, `g_half`, `u_inv`, `u_cap`. A plain up has zeros.
    scales: [f32; 4],
    /// The `gate`, `up` and `half` taps.
    taps: [Tap; 3],
    cap: Option<Tap>,
    split: bool,
}

fn find_situ(tree: &Tree, at: T) -> Option<Found> {
    if let Some(f) = Named::<3, 1, 4, 0, 4>::find(tree, at, &SITU) {
        let [gate, up, half, cap] = f.taps;
        return Some(Found {
            ports: f.inputs,
            scales: f.values,
            taps: [gate, up, half],
            cap: Some(cap),
            split: f.body == SITU_BODIES[1],
        });
    }
    let f = Named::<3, 1, 2, 0, 3>::find(tree, at, &PLAIN)?;
    let [g_inv, g_half] = f.values;
    Some(Found {
        ports: f.inputs,
        scales: [g_inv, g_half, 0.0, 0.0],
        taps: f.taps,
        cap: None,
        split: f.body == PLAIN_BODIES[1],
    })
}

/// `out * inv` is `want`, with a positive finite `out`.
fn paired(inv: f32, out: f32, want: f32) -> bool {
    out > 0.0 && out.is_finite() && inv.is_finite() && (inv * out - want).abs() <= 1e-5
}

pub(super) struct DualMats {
    pub x: T,
    pub w_gate: T,
    pub w_up: T,
    pub n: usize,
    pub k: usize,
    pub kind: WeightKind,
    pub x_bf16: bool,
    pub form: &'static dyn Stored,
}

/// Validates paired `gate`/`up` matmuls sharing input `x` and weight shape.
pub(super) fn match_dual_mats(tree: &Tree, gate_t: T, up_t: T) -> Option<DualMats> {
    let g_node = tree.node(gate_t);
    let u_node = tree.node(up_t);
    if g_node.term != Term::Op(Op::Matmul) || u_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    form_bf16(g_node.form)?;
    form_bf16(u_node.form)?;
    let [x_g, w_gate] = g_node.args[..] else {
        return None;
    };
    let [x_u, w_up] = u_node.args[..] else {
        return None;
    };
    if x_g != x_u || !tree.leaf(w_gate) || !tree.leaf(w_up) {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x_g).form)?;
    let wg_node = tree.node(w_gate);
    let wu_node = tree.node(w_up);
    let [n, k] = wg_node.shape[..] else {
        return None;
    };
    if wu_node.shape != wg_node.shape || wg_node.form.name() != wu_node.form.name() {
        return None;
    }
    let kind = WeightKind::from_form(wg_node.form)?;
    Some(DualMats {
        x: x_g,
        w_gate,
        w_up,
        n,
        k,
        kind,
        x_bf16,
        form: wg_node.form,
    })
}

/// The SiTU composite that ends at `at`.
pub(super) fn match_situ(tree: &Tree, at: T, max_rows: usize) -> Option<SituSite> {
    let found = find_situ(tree, at)?;
    let [x, w_gate, w_up] = found.ports;
    let [g_inv, g_half, u_inv, u_cap] = found.scales;
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [gate_bf16, up_bf16, half_bf16] = found.taps.map(|t| form_bf16(t.form));
    let cap_bf16 = match &found.cap {
        Some(cap) => paired(u_inv, u_cap, 1.0).then(|| form_bf16(cap.form))??,
        None => false,
    };
    paired(g_inv, g_half, if found.split { 1.0 } else { 0.5 }).then_some(())?;
    let (wg_node, wu_node) = (tree.node(w_gate), tree.node(w_up));
    let [n, k] = wg_node.shape[..] else {
        return None;
    };
    let same = wu_node.shape == wg_node.shape && wg_node.form.name() == wu_node.form.name();
    (same && tree.leaf(w_gate) && tree.leaf(w_up)).then_some(())?;
    let kind = WeightKind::from_form(wg_node.form)?;
    let x_elems = tree.elements(x);
    let shaped = tree.node(x).shape.last() == Some(&k) && tree.node(at).shape.last() == Some(&n);
    (shaped && k != 0 && x_elems.is_multiple_of(k)).then_some(())?;
    let m = x_elems / k;
    if m == 0 || m > max_rows.min(MAX_SITU_M) || tree.elements(at) != m * n {
        return None;
    }
    check_situ_bounds(kind, m, n, k)?;
    let io_flags = u32::from(x_bf16)
        | (u32::from(y_bf16) << 1)
        | (u32::from(gate_bf16?) << 2)
        | (u32::from(up_bf16?) << 3)
        | (u32::from(half_bf16?) << 4)
        | (u32::from(found.split) << 5)
        | (u32::from(cap_bf16) << 6);
    Some(SituSite {
        x,
        w_gate,
        w_up,
        m,
        n,
        k,
        kind,
        io_flags,
        g_inv,
        g_half,
        u_inv,
        u_cap,
        form: wg_node.form,
    })
}

/// Matches unscaled `M <= 8` SiTU-fed `Add(Matmul, residual)` choices at `at`.
pub(super) fn match_down_adds(tree: &Tree, at: T) -> Vec<DownAddSite> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return Vec::new();
    }
    let Some(y_bf16) = form_bf16(node.form) else {
        return Vec::new();
    };
    let [a, b] = node.args[..] else {
        return Vec::new();
    };
    if a == b {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (mat_t, res_t) in [(a, b), (b, a)] {
        if tree.root(mat_t) {
            continue;
        }
        let mat_node = tree.node(mat_t);
        if mat_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let Some(mid_bf16) = form_bf16(mat_node.form) else {
            continue;
        };
        let Some(res_bf16) = form_bf16(tree.node(res_t).form) else {
            continue;
        };
        if tree.node(res_t).shape != node.shape {
            continue;
        }
        let [x, w] = mat_node.args[..] else {
            continue;
        };
        if !tree.leaf(w) {
            continue;
        }
        let Some(situ) = match_situ(tree, x, MAX_SITU_M) else {
            continue;
        };
        let m = situ.m;
        let Some(x_bf16) = form_bf16(tree.node(x).form) else {
            continue;
        };
        let w_node = tree.node(w);
        let [n, k] = w_node.shape[..] else {
            continue;
        };
        if tree.node(x).shape.last() != Some(&k)
            || tree.node(at).shape.last() != Some(&n)
            || tree.elements(x) != m * k
            || tree.elements(res_t) != m * n
            || tree.elements(at) != m * n
        {
            continue;
        }
        let Some(kind) = WeightKind::from_form(w_node.form).filter(|k| k.is_mx8()) else {
            continue;
        };
        if check_situ_bounds(kind, m, n, k).is_none() {
            continue;
        }
        let io_flags = u32::from(x_bf16)
            | (u32::from(y_bf16) << 1)
            | (u32::from(res_bf16) << 2)
            | (u32::from(mid_bf16) << 3);
        out.push(DownAddSite {
            x,
            w,
            res: res_t,
            m,
            n,
            k,
            io_flags,
            form: w_node.form,
        });
    }
    out
}
