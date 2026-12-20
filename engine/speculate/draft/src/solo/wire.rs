//! Wire encoding and decoding for solo SPMD speculative requests.

use super::SpecReq;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::Request;
use tessera_engine_hooks::lanes::{decode_patches, encode_patches};
use tessera_speculate_tree::{MAX_TREE_NODES, TreeConfig};

/// Wire tag identifying an SPMD speculative request header.
const SPEC_REQ_TAG: u32 = 1;
/// Wire tag identifying an SPMD Gumbel-coupled request header.
const SPEC_REQ_GUMBEL_TAG: u32 = 2;
/// Wire tag identifying an SPMD speculative request header with `draft_temp_cap`.
const SPEC_REQ_CAP_TAG: u32 = 3;
/// Wire tag for an SPMD speculative request with tree config.
const SPEC_REQ_TREE_TAG: u32 = 4;
/// Wire tag for an SPMD guided speculative request header.
const SPEC_REQ_GUIDED_TAG: u32 = 5;

pub(super) type DecodedReq<T> = (SpecReq, Vec<(u32, Vec<u32>)>, T);

pub(super) fn encode_req(
    spec_req: &SpecReq,
    patches: &[(u32, &[u32])],
    extra: impl FnOnce(&mut Writer),
) -> Vec<u8> {
    let (chunk, gumbel, cap) = (
        spec_req.chunk.unwrap_or(0) as u32,
        u32::from(spec_req.gumbel),
        spec_req.draft_temp_cap,
    );
    let (flags, cb) = (
        gumbel | (u32::from(cap.is_some()) << 1),
        cap.unwrap_or(0.0).to_bits(),
    );
    let mut w = Writer(Vec::new());
    if spec_req.guided {
        w.u32(SPEC_REQ_GUIDED_TAG).u32(chunk).u32(flags).u32(cb);
    } else if let Some(t) = spec_req.tree {
        let tf = flags | (u32::from(t.cost_prune) << 2);
        w.u32(SPEC_REQ_TREE_TAG).u32(chunk).u32(tf).u32(cb);
        for v in [t.budget as u32, t.max_width as u32, t.max_depth as u32] {
            w.u32(v);
        }
        for f in [t.temp, t.gumbel_tau, t.gumbel_mix, t.min_prob] {
            w.u32(f.to_bits());
        }
    } else if cap.is_some() {
        w.u32(SPEC_REQ_CAP_TAG).u32(chunk).u32(gumbel).u32(cb);
    } else {
        let tag = [SPEC_REQ_TAG, SPEC_REQ_GUMBEL_TAG][gumbel as usize];
        w.u32(tag).u32(chunk);
    }
    spec_req.request.encode(&mut w);
    encode_patches(&mut w, patches);
    extra(&mut w);
    w.0
}

fn decode_cap(raw: f32) -> Option<f32> {
    (raw.is_finite() && raw >= 0.0).then_some(raw)
}

fn decode_head(r: &mut Reader) -> Option<(usize, u32, Option<f32>)> {
    let (chunk, flags, raw) = (r.u32()? as usize, r.u32()?, f32::from_bits(r.u32()?));
    let cap = match (flags & 2) != 0 {
        true => Some(decode_cap(raw)?),
        false => None,
    };
    Some((chunk, flags, cap))
}

pub(super) fn decode_req<T>(
    bytes: &[u8],
    extra: impl FnOnce(&mut Reader) -> Option<T>,
) -> Option<DecodedReq<T>> {
    let mut r = Reader(bytes);
    let tag = r.u32()?;
    let (chunk, gumbel, draft_temp_cap, tree, guided) = match tag {
        SPEC_REQ_TAG | SPEC_REQ_GUMBEL_TAG => (
            r.u32()? as usize,
            tag == SPEC_REQ_GUMBEL_TAG,
            None,
            None,
            false,
        ),
        SPEC_REQ_CAP_TAG => {
            let (chunk, gumbel, cap) = (
                r.u32()? as usize,
                r.u32()? != 0,
                decode_cap(f32::from_bits(r.u32()?))?,
            );
            (chunk, gumbel, Some(cap), None, false)
        }
        SPEC_REQ_TREE_TAG => {
            let (chunk, flags, cap) = decode_head(&mut r)?;
            let (b, w, d) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
            let f = [r.u32()?, r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if b <= 1 || !f.into_iter().all(f32::is_finite) {
                return None;
            }
            let cfg = TreeConfig {
                budget: b.min(MAX_TREE_NODES),
                max_width: w.max(1),
                max_depth: d,
                temp: f[0],
                gumbel_tau: f[1],
                gumbel_mix: f[2].clamp(0.0, 1.0),
                min_prob: f[3].clamp(0.0, 1.0),
                cost_prune: (flags & 4) != 0,
            };
            (chunk, (flags & 1) != 0, cap, Some(cfg), false)
        }
        SPEC_REQ_GUIDED_TAG => {
            let (chunk, flags, cap) = decode_head(&mut r)?;
            (chunk, (flags & 1) != 0, cap, None, true)
        }
        _ => return None,
    };
    let (request, patches, policy) = (
        Request::decode(&mut r)?,
        decode_patches(&mut r)?,
        extra(&mut r)?,
    );
    let req = SpecReq {
        request,
        chunk: (chunk > 0).then_some(chunk),
        gumbel,
        draft_temp_cap,
        tree,
        guided,
        residual: true,
    };
    r.is_empty().then_some((req, patches, policy))
}
