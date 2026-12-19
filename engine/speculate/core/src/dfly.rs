//! Hy4-flash DFly2 graph preparation and step tensor packing.

use tessera_engine_hooks::{Error, TapsIn, context_bucket, copy_pad_rows, row_bucket};
use tessera_graph::DimName::{self, Context, Picks, Rows, Seqs};
use tessera_interp::Tensor;
use tessera_lower::Slot;
use tessera_run::Run;

/// One device-to-device slice copy for a DFly2 tap input.
#[derive(Clone, Copy)]
pub struct DflyCopy {
    pub input: usize,
    pub src: u64,
    pub dst_row: usize,
    pub rows: usize,
    pub pad_to: usize,
    pub width: usize,
}

/// Copies `rows` at `dst_row` and pads tail to `pad_to`.
pub fn fill_d2d(runner: &mut dyn Run, dst: Slot, copy: DflyCopy) -> Result<(), Error> {
    let shape = (copy.dst_row, copy.rows, copy.pad_to, copy.width);
    copy_pad_rows(runner, dst, copy.src, shape)
}

/// Prepared DFly2 step feeds, copies, and dim sizes.
pub struct DflyStep {
    pub feeds: [Option<Tensor>; 9],
    pub copies: Vec<DflyCopy>,
    pub sizes: [(DimName, u64); 4],
}

/// Per-sequence slice inside a batched DFly2 step.
pub struct DflySeq<'a> {
    pub slot: u32,
    pub ctx_start: u32,
    pub ctx_len: usize,
    pub taps: TapsIn<'a>,
    pub anchor_row: usize,
    pub anchor_pos: u32,
    pub mrope_delta: i32,
    pub bonus_tok: u32,
}

/// Step arguments for packing one batched DFly2 launch.
pub struct DflyBatchArgs<'a> {
    pub slots: usize,
    pub context: usize,
    pub draft_k: usize,
    pub mask_token: u32,
    pub kv_width: usize,
    pub hidden: usize,
    pub seqs: &'a [DflySeq<'a>],
}

/// Packs feeds, copies, and sizes for batched DFly2 steps.
pub fn pack_step_batch(a: DflyBatchArgs<'_>) -> Result<DflyStep, Error> {
    if a.seqs.is_empty() {
        return Err(Error::Rows);
    }
    let picks = a.seqs.len();
    let block = a.draft_k + 1;
    let queries = picks * block;
    let total_ctx: usize = a.seqs.iter().map(|s| s.ctx_len).sum();
    if total_ctx == 0 || total_ctx > a.context {
        return Err(Error::Rows);
    }
    let filled = row_bucket(total_ctx).min(a.context);
    let mut max_pos = 0usize;
    let mut block_tokens = Vec::with_capacity(queries);
    let mut block_pos = Vec::with_capacity(queries);
    let mut rope_pos = Vec::with_capacity(queries);
    let mut block_slots = Vec::with_capacity(queries);
    let mut slot0_mask = vec![0.0f32; queries];
    let mut kv_pos = Vec::with_capacity(filled + queries);
    let mut kv_slots = Vec::with_capacity(filled + queries);
    let mut host_kv: Option<Vec<f32>> = None;
    let mut host_hid: Option<Vec<f32>> = None;
    let mut last_kv_row: Option<Vec<f32>> = None;
    let mut copies = Vec::new();
    let mut ctx_dst_row = 0usize;
    let (mut last_slot, mut last_pos) = (0u32, 0u32);

    for (b, seq) in a.seqs.iter().enumerate() {
        if seq.ctx_len == 0 || seq.anchor_row >= seq.ctx_len {
            return Err(Error::Rows);
        }
        max_pos = max_pos
            .max(seq.ctx_start as usize + seq.ctx_len)
            .max(seq.anchor_pos as usize + block);
        slot0_mask[b * block] = 1.0;
        for i in 0..block {
            block_tokens.push(if i == 0 { seq.bonus_tok } else { a.mask_token });
            let p = ((seq.anchor_pos as usize + i).min(a.context - 1)) as u32;
            block_pos.push(p);
            rope_pos.push((p as i32 + seq.mrope_delta).max(0) as u32);
            block_slots.push(seq.slot);
        }
        for i in 0..seq.ctx_len {
            kv_pos.push(seq.ctx_start + i as u32);
            kv_slots.push(seq.slot);
        }
        last_slot = seq.slot;
        last_pos = seq.ctx_start + seq.ctx_len as u32 - 1;

        let packed_w = a.kv_width + a.hidden;
        match seq.taps {
            TapsIn::Device { addr, rows, stride } => {
                let stride = if stride == 0 { packed_w } else { stride };
                if rows < seq.ctx_len || stride < packed_w {
                    return Err(Error::Rows);
                }
                let last_seq = b + 1 == picks;
                for r in 0..seq.ctx_len {
                    let is_tail = last_seq && r + 1 == seq.ctx_len;
                    copies.push(DflyCopy {
                        input: 4,
                        src: addr + (r * stride * 4) as u64,
                        dst_row: ctx_dst_row + r,
                        rows: 1,
                        pad_to: if is_tail { filled } else { 0 },
                        width: a.kv_width,
                    });
                }
                copies.push(DflyCopy {
                    input: 5,
                    src: addr + ((seq.anchor_row * stride + a.kv_width) * 4) as u64,
                    dst_row: b,
                    rows: 1,
                    pad_to: 0,
                    width: a.hidden,
                });
            }
            TapsIn::Host(buf) => {
                if buf.len() < seq.ctx_len * packed_w {
                    return Err(Error::Rows);
                }
                let kv_buf = host_kv.get_or_insert_with(|| Vec::with_capacity(filled * a.kv_width));
                let hid_buf = host_hid.get_or_insert_with(|| Vec::with_capacity(picks * a.hidden));
                for r in 0..seq.ctx_len {
                    let lo = r * packed_w;
                    kv_buf.extend_from_slice(&buf[lo..lo + a.kv_width]);
                }
                let last_lo = (seq.ctx_len - 1) * packed_w;
                last_kv_row = Some(buf[last_lo..last_lo + a.kv_width].to_vec());
                let h_lo = seq.anchor_row * packed_w + a.kv_width;
                hid_buf.extend_from_slice(&buf[h_lo..h_lo + a.hidden]);
            }
        }
        ctx_dst_row += seq.ctx_len;
    }

    kv_pos.resize(filled, last_pos);
    kv_slots.resize(filled, last_slot);
    kv_pos.extend_from_slice(&block_pos);
    kv_slots.extend_from_slice(&block_slots);

    let (ctx_kv_t, target_hid_t) = match (host_kv, host_hid) {
        (Some(mut kv_buf), Some(hid_buf)) => {
            if let Some(last_row) = &last_kv_row {
                for _ in total_ctx..filled {
                    kv_buf.extend_from_slice(last_row);
                }
            }
            (
                Some(Tensor::f32(vec![filled, a.kv_width], kv_buf)),
                Some(Tensor::f32(vec![picks, a.hidden], hid_buf)),
            )
        }
        (None, None) => (None, None),
        _ => return Err(Error::Rows),
    };

    let feeds = [
        Some(Tensor::u32(vec![queries], block_tokens)),
        Some(Tensor::u32(vec![queries], block_pos)),
        Some(Tensor::u32(vec![queries], rope_pos)),
        Some(Tensor::u32(vec![queries], block_slots)),
        ctx_kv_t,
        target_hid_t,
        Some(Tensor::u32(vec![filled + queries], kv_pos)),
        Some(Tensor::u32(vec![filled + queries], kv_slots)),
        Some(Tensor::f32(vec![queries, 1], slot0_mask)),
    ];
    let sizes = [
        (Seqs, a.slots as u64),
        (Rows, filled as u64),
        (Context, context_bucket(max_pos.min(a.context), a.context)),
        (Picks, picks as u64),
    ];
    Ok(DflyStep {
        feeds,
        copies,
        sizes,
    })
}
