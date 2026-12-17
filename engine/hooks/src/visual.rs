//! Multimodal visual embedding and 3D M-RoPE input packing.

use crate::{Row, VisualPrompt};
use sha2::{Digest, Sha256};
use tessera_graph::{Graph, Port, Role};
use tessera_interp::Tensor;

/// Whether the engine fills input ports of `role`.
pub fn fillable(role: Role) -> bool {
    matches!(
        role,
        Role::Tokens
            | Role::Positions
            | Role::Slots
            | Role::Picks
            | Role::Allowed
            | Role::Candidates
            | Role::Ple
            | Role::Mrope
            | Role::Visual
            | Role::VisualMask
            | Role::FramePositions
            | Role::SlotBias
    )
}

/// Fills a multimodal visual or M-RoPE input port.
pub fn fill_port(
    graph: &Graph,
    port: &Port,
    slot_visual: &[Option<VisualPrompt>],
    rows: &[Row],
    filled: usize,
    order: Option<&[usize]>,
) -> Tensor {
    let at = |i: usize| {
        let r = rows[order.map_or(i, |p| p[i]).min(rows.len() - 1)];
        let v = slot_visual.get(r.slot as usize).and_then(|v| v.as_ref());
        (r.position, v)
    };
    match port.role {
        Role::Mrope => {
            let mut data = Vec::with_capacity(filled * 3);
            for i in 0..filled {
                let (p, v) = at(i);
                data.extend_from_slice(&v.map_or([p, p, p], |v| v.mrope_at(p)));
            }
            Tensor::u32(vec![filled, 3], data)
        }
        Role::Visual => {
            let hidden = port
                .ty
                .shape
                .0
                .last()
                .and_then(|d| d.value(&graph.dims, &|_| None))
                .unwrap_or(0) as usize;
            let mut data = vec![0.0f32; filled * hidden];
            for i in 0..filled {
                let (p, v) = at(i);
                if let Some(emb) = v.and_then(|v| v.embed_at(p))
                    && emb.len() == hidden
                {
                    data[i * hidden..(i + 1) * hidden].copy_from_slice(emb);
                }
            }
            Tensor::f32(vec![filled, hidden], data)
        }
        _ => {
            let text = |i| {
                let (p, v) = at(i);
                if v.is_some_and(|v| v.embed_at(p).is_some()) {
                    0.0f32
                } else {
                    1.0
                }
            };
            Tensor::f32(vec![filled, 1], (0..filled).map(text).collect())
        }
    }
}

/// Builds match-only keys for retained rows.
pub fn match_key(tokens: &[u32], visual: Option<&VisualPrompt>) -> Option<Vec<u128>> {
    let mut key: Vec<u128> = tokens.iter().copied().map(u128::from).collect();
    let Some(visual) = visual else {
        return Some(key);
    };
    if visual.hidden == 0 || visual.spans.is_empty() {
        return None;
    }
    let mut end = 0;
    for span in &visual.spans {
        let pos = span.pos as usize;
        let len = span.len as usize;
        if pos < end || len == 0 || span.pos.checked_add(span.len).is_none() {
            return None;
        }
        end = pos.checked_add(len)?;
        if pos >= tokens.len() {
            continue;
        }
        let off = (span.embed_off as usize).checked_mul(visual.hidden)?;
        let count = len.checked_mul(visual.hidden)?;
        let rows = visual.embeddings.get(off..off.checked_add(count)?)?;
        let mut hash = Sha256::new();
        hash.update(visual.hidden.to_le_bytes());
        for n in [span.len, span.grid_h, span.grid_w, span.row_stride] {
            hash.update(n.to_le_bytes());
        }
        let mut bytes = [0; 1024];
        for chunk in rows.chunks(bytes.len() / 4) {
            let buf = &mut bytes[..chunk.len() * 4];
            for (dst, value) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = value.to_bits().to_le_bytes();
            }
            hash.update(buf);
        }
        let digest = hash.finalize();
        // Tag visual rows outside the text domain.
        let tag = (u128::from_le_bytes(digest[..16].try_into().expect("digest prefix"))
            & !(u32::MAX as u128))
            | (1 << 127);
        for token in &mut key[pos..end.min(tokens.len())] {
            *token |= tag;
        }
    }
    Some(key)
}
