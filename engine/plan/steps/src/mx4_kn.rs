//! Repack metadata and CUDA transpose for MXFP4 weights.

use crate::abi::Arg;
use crate::plan::{Plan, Slot};
use std::collections::HashSet;

pub const REPACK_SRC: &str = include_str!("mx4_kn.cu");
pub const REPACK_ENTRY: &str = "ds41_pmx4_repack_kn";
pub const REPACK_THREADS: u32 = 128;

/// Repack geometry for one MXFP4 weight slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mx4KnReq {
    pub slot: Slot,
    pub count: u32,
    pub n: u32,
    pub k: u32,
    pub bytes: usize,
}

/// Extracts validated repack dimensions from `slot`.
pub fn req_of(slot: Slot) -> Option<Mx4KnReq> {
    if slot.form.name() != "mxfp4" {
        return None;
    }
    let (axes, dims) = slot.axes();
    if dims != 3 {
        return None;
    }
    let [count, n, k, _] = axes;
    if count == 0 || n == 0 || k == 0 || !n.is_multiple_of(8) || !k.is_multiple_of(32) {
        return None;
    }
    let elems = count.checked_mul(n)?.checked_mul(k)?;
    let bytes = count.checked_mul(n)?.checked_mul(k / 32)?.checked_mul(17)?;
    if slot.len != elems || slot.bytes() != bytes {
        return None;
    }
    Some(Mx4KnReq {
        slot,
        count: u16::try_from(count).ok()? as u32,
        n: u32::try_from(n).ok()?,
        k: u32::try_from(k).ok()?,
        bytes,
    })
}

/// Deduplicated `Arg::Mx4Kn` weight slots referenced by `plan`.
pub fn plan_reqs(plan: &Plan) -> Vec<Mx4KnReq> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for step in &plan.steps {
        if !step
            .reads
            .iter()
            .any(|r| r.form.name() == "mxfp4" && r.dims == 3)
        {
            continue;
        }
        for launch in step.launches() {
            for arg in &launch.args {
                if let Arg::Mx4Kn(slot) = *arg
                    && seen.insert((slot.buffer, slot.offset, slot.len, slot.dims, slot.shape))
                    && let Some(req) = req_of(slot)
                {
                    out.push(req);
                }
            }
        }
    }
    out
}

/// True when two device byte spans overlap.
pub fn spans_overlap(a_lo: u64, a_len: usize, b_lo: u64, b_len: usize) -> bool {
    a_len > 0
        && b_len > 0
        && a_lo < b_lo.saturating_add(b_len as u64)
        && b_lo < a_lo.saturating_add(a_len as u64)
}
