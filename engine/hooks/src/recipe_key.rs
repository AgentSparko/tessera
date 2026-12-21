//! Canonical recipe fingerprint for disk KV prefix isolation.

use std::collections::BTreeMap;
use tessera_graph::{DType, Graph, sums_ranks};
use tessera_lower::form::{ActMode, Load, Pins, Site, Spot};
use tessera_lower::{Compute, Recipe, Scoped, Wires};

/// Canonical words for `recipe` and resolved sum wires.
pub fn recipe_words(recipe: &Recipe, graph: &Graph) -> Option<Vec<u32>> {
    let Recipe {
        pins,
        sums,
        compute,
        dtype: _,
        shape,
        favor,
        require_favored: _,
        barred,
        scoped,
        launch: _,
        kept,
        kept_rows: _,
        index_rows: _,
        rules,
        config,
    } = recipe;
    let Pins {
        weights,
        activations,
        act_mode,
        act_dtypes,
        kept: kept_form,
        kept_mode,
        outputs,
        sites,
        named,
        spots,
        input_scales,
        mixed,
        share_align,
    } = pins;
    let Wires {
        all: sum_all,
        named: sum_named,
        spots: sum_spots,
    } = sums;
    let mut out = if input_scales.is_empty() {
        vec![1]
    } else {
        let mut v = vec![2, input_scales.len() as u32];
        for (path, scale) in input_scales.iter() {
            push_str(&mut v, path);
            v.push(scale.to_bits());
        }
        v
    };
    push_compute(&mut out, *compute);
    push_str(&mut out, kept.name());
    push_str(&mut out, weights.name());
    push_str(&mut out, activations.name());
    out.push(match act_mode {
        ActMode::Default | ActMode::Pinned => 0,
        ActMode::Native => 1,
    });
    if !act_dtypes.is_auto() {
        push_str(&mut out, &act_dtypes.format_spec());
    }
    push_str(&mut out, kept_form.name());
    out.push(match kept_mode {
        ActMode::Default | ActMode::Pinned => 0,
        ActMode::Native => 1,
    });
    push_str(&mut out, outputs.name());
    push_sites(&mut out, sites);
    out.push(named.len() as u32);
    for (pat, form) in named {
        push_str(&mut out, pat);
        push_str(&mut out, form.name());
    }
    out.push(spots.len() as u32);
    for Spot {
        at,
        activations,
        kept,
        sites,
    } in spots
    {
        push_str(&mut out, at);
        push_opt(&mut out, activations.map(|f| f.name()), push_str);
        push_opt(&mut out, kept.map(|f| f.name()), push_str);
        push_sites(&mut out, sites);
    }
    out.push(mixed.len() as u32);
    for (path, widths) in mixed {
        push_str(&mut out, path);
        out.push(widths.len() as u32);
        out.extend(widths.iter().copied());
    }
    push_opt(&mut out, *sum_all, |o, d| o.push(dtype_tag(d)));
    push_wire_rules(&mut out, sum_named);
    push_wire_rules(&mut out, sum_spots);
    let wires: Vec<Option<DType>> = graph
        .nodes
        .iter()
        .filter(|n| sums_ranks(&n.op))
        .map(|n| n.numerics.and_then(|m| m.wire))
        .collect();
    out.push(wires.len() as u32);
    for wire in wires {
        push_opt(&mut out, wire, |o, d| o.push(dtype_tag(d)));
    }
    let entries: Vec<(String, u64)> = shape.clone().into();
    out.push(entries.len() as u32);
    for (spot, val) in entries {
        push_str(&mut out, &spot);
        out.extend([val as u32, (val >> 32) as u32]);
    }
    push_opt(&mut out, favor.as_deref(), push_str);
    push_sorted(&mut out, barred);
    out.push(scoped.len() as u32);
    for Scoped {
        at,
        favor,
        barred,
        pick,
        compute,
    } in scoped
    {
        push_str(&mut out, at);
        push_opt(&mut out, favor.as_deref(), push_str);
        push_sorted(&mut out, barred);
        push_opt(&mut out, pick.as_deref(), push_str);
        push_opt(&mut out, *compute, push_compute);
    }
    let mut made: Vec<(&str, &str, [u64; 2])> = Vec::with_capacity(rules.len());
    for r in rules {
        made.push((r.name, r.module, r.propose.digest()?));
    }
    made.sort_by_key(|(name, _, _)| *name);
    out.push(made.len() as u32);
    for (name, module, [lo, hi]) in made {
        push_str(&mut out, module);
        push_str(&mut out, name);
        out.extend([lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]);
    }
    push_opt(&mut out, config.as_deref(), push_str);
    if !share_align.is_empty() {
        out.push(3);
        out.push(share_align.len() as u32);
        for (path, [out_a, in_a]) in share_align.iter() {
            push_str(&mut out, path);
            let (out_a, in_a) = (*out_a as u64, *in_a as u64);
            out.extend([
                out_a as u32,
                (out_a >> 32) as u32,
                in_a as u32,
                (in_a >> 32) as u32,
            ]);
        }
    }
    Some(out)
}

fn push_str(out: &mut Vec<u32>, text: &str) {
    out.push(text.len() as u32);
    out.extend(text.bytes().map(u32::from));
}

fn push_opt<T>(out: &mut Vec<u32>, v: Option<T>, push: impl FnOnce(&mut Vec<u32>, T)) {
    out.push(u32::from(v.is_some()));
    if let Some(v) = v {
        push(out, v);
    }
}

fn push_compute(out: &mut Vec<u32>, c: Compute) {
    out.push(match c {
        Compute::Exact => 0,
        Compute::Bf16 => 1,
    });
}

fn dtype_tag(dt: DType) -> u32 {
    match dt {
        DType::F32 => 0,
        DType::Bf16 => 1,
        DType::F16 => 2,
        DType::Fp8 => 3,
        DType::I32 => 4,
        DType::U32 => 5,
        DType::U8 => 6,
        DType::Bool => 7,
    }
}

fn push_wire_rules(out: &mut Vec<u32>, rules: &[(String, DType)]) {
    out.push(rules.len() as u32);
    for (pat, dt) in rules {
        push_str(out, pat);
        out.push(dtype_tag(*dt));
    }
}

fn site_tag(site: Site) -> u32 {
    match site {
        Site::Norm => 0,
        Site::Softmax => 1,
        Site::Logits => 2,
        Site::Router => 3,
        Site::Residual => 4,
        Site::Attention => 5,
        Site::Matmul => 6,
    }
}

fn push_sites(out: &mut Vec<u32>, sites: &BTreeMap<Site, &'static dyn Load>) {
    out.push(sites.len() as u32);
    for (&site, form) in sites {
        out.push(site_tag(site));
        push_str(out, form.name());
    }
}

fn push_sorted(out: &mut Vec<u32>, items: &[String]) {
    let mut sorted: Vec<&str> = items.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    sorted.dedup();
    out.push(sorted.len() as u32);
    for item in sorted {
        push_str(out, item);
    }
}
