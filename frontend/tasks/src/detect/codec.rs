//! COCO labels, OpenCV LetterBox preprocessing, and NMS-free decoding.

use crate::api::{BoundingBox, Detection};
use tessera_engine::yolo26::STRIDES;

/// Fill byte value Ultralytics LetterBox pads with.
const PAD_BYTE: f32 = 114.0 / 255.0;

/// COCO 2017 class labels in Ultralytics index order.
pub(crate) const COCO_LABELS: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

/// Returns default labels for `nc` classes.
pub(crate) fn default_labels(nc: usize) -> Vec<String> {
    if nc == COCO_LABELS.len() {
        COCO_LABELS.iter().map(|&s| s.to_string()).collect()
    } else {
        (0..nc).map(|i| format!("class_{i}")).collect()
    }
}

/// Geometry mapping between original image and letterboxed input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LetterboxMeta {
    pub(crate) orig_w: usize,
    pub(crate) orig_h: usize,
    pub(crate) new_w: usize,
    pub(crate) new_h: usize,
    pub(crate) pad_x: usize,
    pub(crate) pad_y: usize,
    pub(crate) target_w: usize,
    pub(crate) target_h: usize,
}

/// Fixed-point weight scale matching OpenCV `INTER_LINEAR` (`1 << 11`).
const COEF_SCALE: f64 = 2048.0;
/// Normalization scale mapping `0..=255` to `0.0..=1.0`.
const INV_255: f32 = 1.0 / 255.0;

/// 1D linear sampling coordinate for OpenCV `INTER_LINEAR`.
#[derive(Clone, Copy)]
struct Tap {
    i0: usize,
    i1: usize,
    w0: u32,
    w1: u32,
}

/// Reusable taps and L1 row buffers for [`letterbox_rgb_into`].
#[derive(Default)]
pub(crate) struct LetterboxScratch {
    dims: (usize, usize, usize, usize),
    xtaps: Vec<Tap>,
    ytaps: Vec<Tap>,
    vrows: [Vec<u16>; 4],
}

fn fill_taps(src: usize, dst: usize, out: &mut Vec<Tap>) {
    let scale = src as f64 / dst as f64;
    let last = src - 1;
    out.clear();
    out.reserve(dst);
    for d in 0..dst {
        let f = (d as f64 + 0.5) * scale - 0.5;
        let floor = f.floor();
        let (i0, i1, frac) = if floor < 0.0 {
            (0, 0, 0.0)
        } else if floor >= last as f64 {
            (last, last, 0.0)
        } else {
            let i = floor as usize;
            (i, i + 1, f - floor)
        };
        let w1 = (frac * COEF_SCALE).round() as u32;
        out.push(Tap {
            i0,
            i1,
            w0: (COEF_SCALE as u32) - w1,
            w1,
        });
    }
}

fn resize_v_row(rgb: &[u8], row_bytes: usize, yt: Tap, dst: &mut [u16]) {
    let r0 = &rgb[yt.i0 * row_bytes..(yt.i0 + 1) * row_bytes];
    if yt.i1 == yt.i0 {
        for (d, &a) in dst.iter_mut().zip(r0) {
            *d = u16::from(a) << 7;
        }
    } else {
        let r1 = &rgb[yt.i1 * row_bytes..(yt.i1 + 1) * row_bytes];
        let (w0, w1) = (yt.w0, yt.w1);
        for ((d, &a), &b) in dst.iter_mut().zip(r0).zip(r1) {
            *d = ((u32::from(a) * w0 + u32::from(b) * w1) >> 4) as u16;
        }
    }
}

fn resize_h_one(src: &[u16], xtaps: &[Tap], dst: &mut [f32]) {
    let spx = src.as_chunks::<3>().0;
    for (out_px, xt) in dst.as_chunks_mut::<3>().0.iter_mut().zip(xtaps) {
        let (s0, s1) = (spx[xt.i0], spx[xt.i1]);
        let (w0, w1) = (xt.w0, xt.w1);
        *out_px = [
            (((u32::from(s0[0]) * w0 + u32::from(s1[0]) * w1 + (1 << 17)) >> 18) as f32) * INV_255,
            (((u32::from(s0[1]) * w0 + u32::from(s1[1]) * w1 + (1 << 17)) >> 18) as f32) * INV_255,
            (((u32::from(s0[2]) * w0 + u32::from(s1[2]) * w1 + (1 << 17)) >> 18) as f32) * INV_255,
        ];
    }
}

#[allow(clippy::too_many_arguments)]
fn resize_h_four(
    v0: &[u16],
    v1: &[u16],
    v2: &[u16],
    v3: &[u16],
    xtaps: &[Tap],
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
) {
    let (s0, s1, s2, s3) = (
        v0.as_chunks::<3>().0,
        v1.as_chunks::<3>().0,
        v2.as_chunks::<3>().0,
        v3.as_chunks::<3>().0,
    );
    let (o0, o1, o2, o3) = (
        d0.as_chunks_mut::<3>().0,
        d1.as_chunks_mut::<3>().0,
        d2.as_chunks_mut::<3>().0,
        d3.as_chunks_mut::<3>().0,
    );
    for ((((xt, p0), p1), p2), p3) in xtaps.iter().zip(o0).zip(o1).zip(o2).zip(o3) {
        let (i0, i1, w0, w1) = (xt.i0, xt.i1, xt.w0, xt.w1);
        let a = [s0[i0], s1[i0], s2[i0], s3[i0]];
        let b = [s0[i1], s1[i1], s2[i1], s3[i1]];
        let mut r = [0.0f32; 4];
        let mut g = [0.0f32; 4];
        let mut bl = [0.0f32; 4];
        for k in 0..4 {
            r[k] = (((u32::from(a[k][0]) * w0 + u32::from(b[k][0]) * w1 + (1 << 17)) >> 18) as f32)
                * INV_255;
            g[k] = (((u32::from(a[k][1]) * w0 + u32::from(b[k][1]) * w1 + (1 << 17)) >> 18) as f32)
                * INV_255;
            bl[k] = (((u32::from(a[k][2]) * w0 + u32::from(b[k][2]) * w1 + (1 << 17)) >> 18)
                as f32)
                * INV_255;
        }
        *p0 = [r[0], g[0], bl[0]];
        *p1 = [r[1], g[1], bl[1]];
        *p2 = [r[2], g[2], bl[2]];
        *p3 = [r[3], g[3], bl[3]];
    }
}

fn pad_sides(row: &mut [f32], left_len: usize, right_off: usize) {
    if left_len > 0 {
        row[..left_len].fill(PAD_BYTE);
    }
    if right_off < row.len() {
        row[right_off..].fill(PAD_BYTE);
    }
}

/// Resizes and pads RGB bytes into `out`.
pub(crate) fn letterbox_rgb_into(
    rgb: &[u8],
    orig_w: usize,
    orig_h: usize,
    target_w: usize,
    target_h: usize,
    out: &mut [f32],
    scratch: &mut LetterboxScratch,
) -> LetterboxMeta {
    let r = (target_h as f64 / orig_h as f64).min(target_w as f64 / orig_w as f64);
    let new_w = ((orig_w as f64 * r).round_ties_even().max(1.0) as usize).min(target_w);
    let new_h = ((orig_h as f64 * r).round_ties_even().max(1.0) as usize).min(target_h);
    let dw = (target_w - new_w) as f64 / 2.0;
    let dh = (target_h - new_h) as f64 / 2.0;
    let top = (dh - 0.1).round_ties_even().max(0.0) as usize;
    let left = (dw - 0.1).round_ties_even().max(0.0) as usize;
    let dst_stride = target_w * 3;
    let active_len = new_w * 3;
    let left_len = left * 3;
    let right_off = left_len + active_len;

    if top > 0 {
        out[..top * dst_stride].fill(PAD_BYTE);
    }
    if top + new_h < target_h {
        out[(top + new_h) * dst_stride..target_h * dst_stride].fill(PAD_BYTE);
    }

    if new_w == orig_w && new_h == orig_h {
        for y in 0..new_h {
            let row = &mut out[(top + y) * dst_stride..(top + y + 1) * dst_stride];
            pad_sides(row, left_len, right_off);
            let src_row = &rgb[y * orig_w * 3..(y + 1) * orig_w * 3];
            for (d, &s) in row[left_len..right_off].iter_mut().zip(src_row) {
                *d = f32::from(s) * INV_255;
            }
        }
    } else {
        let dims = (orig_w, orig_h, new_w, new_h);
        if scratch.dims != dims {
            fill_taps(orig_w, new_w, &mut scratch.xtaps);
            fill_taps(orig_h, new_h, &mut scratch.ytaps);
            scratch.dims = dims;
        }
        let row_bytes = orig_w * 3;
        for buf in &mut scratch.vrows {
            buf.resize(row_bytes, 0);
        }
        let mut dy = 0usize;
        while dy + 4 <= new_h {
            for k in 0..4 {
                resize_v_row(rgb, row_bytes, scratch.ytaps[dy + k], &mut scratch.vrows[k]);
            }
            let base = (top + dy) * dst_stride;
            let (r0, rest) = out[base..base + 4 * dst_stride].split_at_mut(dst_stride);
            let (r1, rest) = rest.split_at_mut(dst_stride);
            let (r2, r3) = rest.split_at_mut(dst_stride);
            for r in [&mut *r0, &mut *r1, &mut *r2, &mut *r3] {
                pad_sides(r, left_len, right_off);
            }
            resize_h_four(
                &scratch.vrows[0],
                &scratch.vrows[1],
                &scratch.vrows[2],
                &scratch.vrows[3],
                &scratch.xtaps,
                &mut r0[left_len..right_off],
                &mut r1[left_len..right_off],
                &mut r2[left_len..right_off],
                &mut r3[left_len..right_off],
            );
            dy += 4;
        }
        while dy < new_h {
            resize_v_row(rgb, row_bytes, scratch.ytaps[dy], &mut scratch.vrows[0]);
            let row = &mut out[(top + dy) * dst_stride..(top + dy + 1) * dst_stride];
            pad_sides(row, left_len, right_off);
            resize_h_one(
                &scratch.vrows[0],
                &scratch.xtaps,
                &mut row[left_len..right_off],
            );
            dy += 1;
        }
    }

    LetterboxMeta {
        orig_w,
        orig_h,
        new_w,
        new_h,
        pad_x: left,
        pad_y: top,
        target_w,
        target_h,
    }
}

/// Resizes and pads RGB bytes into NHWC f32.
#[allow(dead_code)]
pub(crate) fn letterbox_rgb(
    rgb: &[u8],
    orig_w: usize,
    orig_h: usize,
    target_w: usize,
    target_h: usize,
) -> (Vec<f32>, LetterboxMeta) {
    let mut out = vec![0.0f32; target_h * target_w * 3];
    let mut scratch = LetterboxScratch::default();
    let meta = letterbox_rgb_into(
        rgb,
        orig_w,
        orig_h,
        target_w,
        target_h,
        &mut out,
        &mut scratch,
    );
    (out, meta)
}

/// Resolves requested class names or numeric ids against `labels`.
pub(crate) fn resolve_classes(
    requested: Option<&[String]>,
    labels: &[String],
) -> Result<Option<Vec<usize>>, String> {
    let Some(list) = requested.filter(|l| !l.is_empty()) else {
        return Ok(None);
    };
    let mut ids = Vec::with_capacity(list.len());
    for raw in list {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let id = if let Ok(id) = name.parse::<usize>() {
            if id < labels.len() {
                id
            } else {
                return Err(format!("unknown class id {id}"));
            }
        } else {
            labels
                .iter()
                .position(|l| l.eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("unknown class label {name:?}"))?
        };
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(Some(ids))
}

/// Decodes one anchor box in letterbox pixels.
fn anchor_box(anchor: usize, raw: &[f32], target_h: usize, target_w: usize) -> [f32; 4] {
    let mut offset = 0usize;
    let (mut row, mut col, mut stride) = (0usize, 0usize, 8.0f32);
    for s in STRIDES {
        let s_u = s as usize;
        let (h, w) = (target_h / s_u, target_w / s_u);
        let n = h * w;
        if anchor < offset + n {
            let local = anchor - offset;
            row = local / w;
            col = local % w;
            stride = s as f32;
            break;
        }
        offset += n;
    }
    let (ax, ay) = (col as f32 + 0.5, row as f32 + 0.5);
    let (l, t, r, b) = (raw[0], raw[1], raw[2], raw[3]);
    [
        (ax - l) * stride,
        (ay - t) * stride,
        (ax + r) * stride,
        (ay + b) * stride,
    ]
}

/// Maps letterboxed `xyxy` coordinates back to original image pixels.
pub(crate) fn scale_box(xyxy: [f32; 4], meta: &LetterboxMeta) -> BoundingBox {
    let gain =
        (meta.target_h as f64 / meta.orig_h as f64).min(meta.target_w as f64 / meta.orig_w as f64);
    let pad_x = ((meta.target_w as f64 - meta.orig_w as f64 * gain) / 2.0 - 0.1).round_ties_even();
    let pad_y = ((meta.target_h as f64 - meta.orig_h as f64 * gain) / 2.0 - 0.1).round_ties_even();
    let (max_x, max_y) = (meta.orig_w as f32, meta.orig_h as f32);
    let sx = |x: f32| (((f64::from(x) - pad_x) / gain) as f32).clamp(0.0, max_x);
    let sy = |y: f32| (((f64::from(y) - pad_y) / gain) as f32).clamp(0.0, max_y);
    BoundingBox {
        x1: sx(xyxy[0]),
        y1: sy(xyxy[1]),
        x2: sx(xyxy[2]),
        y2: sy(xyxy[3]),
    }
}

/// Decodes end-to-end YOLO26 boxes and sigmoid scores without NMS.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_end2end(
    boxes: &[f32],
    scores: &[f32],
    nc: usize,
    meta: &LetterboxMeta,
    conf: f32,
    max_det: usize,
    labels: &[String],
    filter: Option<&[usize]>,
) -> Vec<Detection> {
    if nc == 0 || max_det == 0 || !boxes.len().is_multiple_of(4) {
        return Vec::new();
    }
    let anchors = boxes.len() / 4;
    if scores.len() != anchors * nc {
        return Vec::new();
    }
    let k = max_det.min(anchors);

    // Stage 1: top-k anchors by maximum class score.
    let mut stage1: Vec<(usize, f32)> = Vec::new();
    for a in 0..anchors {
        let best = scores[a * nc..(a + 1) * nc]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if best > conf {
            stage1.push((a, best));
        }
    }
    stage1.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    stage1.truncate(k);

    // Stage 2: top-k `(anchor, class)` pairs across stage-1 anchors.
    let mut stage2: Vec<(usize, usize, usize, f32)> = Vec::with_capacity(stage1.len() * 2);
    for (rank, &(a, _)) in stage1.iter().enumerate() {
        for (c, &s) in scores[a * nc..(a + 1) * nc].iter().enumerate() {
            if s > conf {
                stage2.push((rank, a, c, s));
            }
        }
    }
    stage2.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.2.cmp(&b.2))
    });
    stage2.truncate(k);

    let mut out = Vec::with_capacity(stage2.len());
    for (_, a, c, score) in stage2 {
        if let Some(allowed) = filter
            && !allowed.contains(&c)
        {
            continue;
        }
        let xyxy = anchor_box(a, &boxes[a * 4..a * 4 + 4], meta.target_h, meta.target_w);
        let bbox = scale_box(xyxy, meta);
        let label = labels
            .get(c)
            .cloned()
            .unwrap_or_else(|| format!("class_{c}"));
        out.push(Detection {
            label,
            class_id: c,
            confidence: score,
            bbox,
            keypoints: None,
        });
    }
    out
}
