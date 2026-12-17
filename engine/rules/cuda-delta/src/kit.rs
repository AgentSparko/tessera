//! Helpers the delta rule files share.

pub(crate) use tessera_device::{
    Backend, cuda_rule, flag_bf16, flag_bytes, form_bf16, kernel_file, needs,
};
use tessera_lower::form::Load as Stored;
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{Arg, Keeping, Step, sites};

/// Converts a matched `sites::Ssm` into a shared `sites::Delta` descriptor.
pub(crate) fn ssm_to_delta(s: sites::Ssm) -> sites::Delta {
    sites::Delta {
        scale: 1.0,
        reads: [s.reads[2], s.reads[1], s.reads[0], s.reads[3], s.reads[4]],
        state: s.state,
        seqs: s.seqs,
        rows: s.rows,
        heads: s.heads,
        kv_heads: s.groups,
        key_width: s.state_dim,
        width: s.head_dim,
        vector_decay: false,
        householder: 1,
    }
}

/// Builds the common 17-argument launch vector for CUDA delta/SSM kernels.
pub(crate) fn delta_args(
    site: &sites::Delta,
    keeping: Keeping,
    step: &Step,
    store: usize,
) -> Vec<Arg> {
    let mut args: Vec<_> = (0..8).map(|i| step.read(i)).collect();
    args.extend([step.out(), keeping.keep(step), Arg::value(&site.scale)]);
    args.extend([site.seqs, site.heads, site.kv_heads, site.width].map(Arg::count));
    args.extend([Arg::size(keeping.rows(site.rows)), Arg::count(store)]);
    args
}

/// Computes SSM byte loads for CUDA kernels.
pub(crate) fn ssm_io_load(
    d: &sites::Delta,
    keeping: Keeping,
    narrow: u8,
) -> (usize, usize, Vec<f64>, f64) {
    let (rows, active) = (d.rows.most().max(1), d.seqs.min(d.rows.most().max(1)));
    let state_b = (active * d.heads * d.key_width * d.width * 4) as f64;
    let v_b = flag_bytes(narrow, 2, rows * d.heads * d.width);
    let o_b = flag_bytes(narrow, 5, rows * d.heads * d.width);
    let qk = rows * d.kv_heads * d.key_width;
    let qkd_b = flag_bytes(narrow, 0, qk)
        + flag_bytes(narrow, 1, qk)
        + flag_bytes(narrow, 3, rows * d.heads)
        + flag_bytes(narrow, 4, rows * d.heads);
    let written = if keeping == Keeping::Peeks {
        o_b
    } else {
        state_b + o_b
    };
    (rows, active, vec![state_b + v_b, qkd_b], written)
}

/// Checks whether a CUDA delta input form matches `io_flags`.
pub(crate) fn accepts_io(io_flags: u8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some(flag_bf16(io_flags, input as u8)),
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

/// Checks whether a CUDA delta output form matches `io_flags`.
pub(crate) fn emits_io(io_flags: u8, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(io_flags, 5))
}
