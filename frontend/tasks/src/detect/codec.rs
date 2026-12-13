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

/// 1D linear sampling coordinate for OpenCV `INTER_LINEAR`.
struct Tap {
    i0: usize,
    i1: usize,
    w0: f32,
    w1: f32,
}

fn linear_taps(src: usize, dst: usize) -> Vec<Tap> {
    let scale = src as f64 / dst as f64;
    let last = src - 1;
    let mut taps = Vec::with_capacity(dst);
    for d in 0..dst {
        let f = (d as f64 + 0.5) * scale - 0.5;
        let floor = f.floor();
        let (i0, i1, frac) = if floor < 0.0 {
            (0, 0, 0.0)
        } else if floor >= last as f64 {
            (last, last, 0.0)
        } else {
            let i = floor as usize;
            (i, i + 1, (f - floor) as f32)
        };
        taps.push(Tap {
            i0,
            i1,
            w0: 1.0 - frac,
            w1: frac,
        });
    }
    taps
}

/// Resizes and pads RGB bytes into NHWC f32.
pub(crate) fn letterbox_rgb(
    rgb: &[u8],
    orig_w: usize,
    orig_h: usize,
    target_w: usize,
    target_h: usize,
) -> (Vec<f32>, LetterboxMeta) {
    let r = (target_h as f64 / orig_h as f64).min(target_w as f64 / orig_w as f64);
    let new_w = ((orig_w as f64 * r).round_ties_even().max(1.0) as usize).min(target_w);
    let new_h = ((orig_h as f64 * r).round_ties_even().max(1.0) as usize).min(target_h);
    let dw = (target_w - new_w) as f64 / 2.0;
    let dh = (target_h - new_h) as f64 / 2.0;
    let top = (dh - 0.1).round_ties_even().max(0.0) as usize;
    let left = (dw - 0.1).round_ties_even().max(0.0) as usize;

    let mut out = vec![PAD_BYTE; target_h * target_w * 3];
    let inv = 1.0f32 / 255.0;
    if new_w == orig_w && new_h == orig_h {
        for y in 0..new_h {
            let src_row = &rgb[y * orig_w * 3..(y + 1) * orig_w * 3];
            let dst_off = ((top + y) * target_w + left) * 3;
            for (d, &s) in out[dst_off..dst_off + new_w * 3].iter_mut().zip(src_row) {
                *d = f32::from(s) * inv;
            }
        }
    } else {
        let xtaps = linear_taps(orig_w, new_w);
        let ytaps = linear_taps(orig_h, new_h);
        let row_stride = orig_w * 3;
        for (dy, yt) in ytaps.iter().enumerate() {
            let r0 = &rgb[yt.i0 * row_stride..(yt.i0 + 1) * row_stride];
            let r1 = &rgb[yt.i1 * row_stride..(yt.i1 + 1) * row_stride];
            let dst_base = ((top + dy) * target_w + left) * 3;
            for (dx, xt) in xtaps.iter().enumerate() {
                let (a0, a1) = (xt.i0 * 3, xt.i1 * 3);
                let (w00, w01) = (yt.w0 * xt.w0, yt.w0 * xt.w1);
                let (w10, w11) = (yt.w1 * xt.w0, yt.w1 * xt.w1);
                let out_px = &mut out[dst_base + dx * 3..dst_base + dx * 3 + 3];
                for c in 0..3 {
                    let v = f32::from(r0[a0 + c]) * w00
                        + f32::from(r0[a1 + c]) * w01
                        + f32::from(r1[a0 + c]) * w10
                        + f32::from(r1[a1 + c]) * w11;
                    out_px[c] = v.round().clamp(0.0, 255.0) * inv;
                }
            }
        }
    }

    let meta = LetterboxMeta {
        orig_w,
        orig_h,
        new_w,
        new_h,
        pad_x: left,
        pad_y: top,
        target_w,
        target_h,
    };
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
        for part in raw.split(',') {
            let name = part.trim();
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
    }
    Ok((!ids.is_empty()).then_some(ids))
}

/// Returns `(ax, ay, stride)` grid coordinates for `anchor`.
fn anchor_grid(anchor: usize, target_h: usize, target_w: usize) -> (f32, f32, f32) {
    let mut offset = 0usize;
    for s in STRIDES {
        let s_u = s as usize;
        let (h, w) = (target_h / s_u, target_w / s_u);
        let n = h * w;
        if anchor < offset + n {
            let local = anchor - offset;
            return ((local % w) as f32 + 0.5, (local / w) as f32 + 0.5, s as f32);
        }
        offset += n;
    }
    (0.5, 0.5, 8.0)
}

/// Decodes one anchor box in letterbox pixels.
fn anchor_box(anchor: usize, raw: &[f32], target_h: usize, target_w: usize) -> [f32; 4] {
    let (ax, ay, stride) = anchor_grid(anchor, target_h, target_w);
    let (l, t, r, b) = (raw[0], raw[1], raw[2], raw[3]);
    [
        (ax - l) * stride,
        (ay - t) * stride,
        (ax + r) * stride,
        (ay + b) * stride,
    ]
}

/// Decodes and rescales Pose26 keypoints to original image pixels.
pub(crate) fn decode_keypoints(
    anchor: usize,
    raw: &[f32],
    kpts: usize,
    kpt_dim: usize,
    meta: &LetterboxMeta,
) -> Vec<[f32; 3]> {
    let (ax, ay, stride) = anchor_grid(anchor, meta.target_h, meta.target_w);
    let gain_x = meta.new_w as f64 / meta.orig_w as f64;
    let gain_y = meta.new_h as f64 / meta.orig_h as f64;
    let (pad_x, pad_y) = (meta.pad_x as f64, meta.pad_y as f64);
    let (max_x, max_y) = (meta.orig_w as f32, meta.orig_h as f32);
    let mut out = Vec::with_capacity(kpts);
    for j in 0..kpts {
        let base = j * kpt_dim;
        let lx = (raw[base] + ax) * stride;
        let ly = (raw[base + 1] + ay) * stride;
        let vis = if kpt_dim >= 3 {
            1.0 / (1.0 + (-raw[base + 2]).exp())
        } else {
            1.0
        };
        let x = (((f64::from(lx) - pad_x) / gain_x) as f32).clamp(0.0, max_x);
        let y = (((f64::from(ly) - pad_y) / gain_y) as f32).clamp(0.0, max_y);
        out.push([x, y, vis]);
    }
    out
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

/// Optional raw Pose26 keypoints attached to end-to-end decoding.
pub(crate) struct ExtraKpts<'a> {
    pub raw: &'a [f32],
    pub kpts: usize,
    pub kpt_dim: usize,
}

/// Decodes end-to-end boxes, scores, optional agnostic top-k, and keypoints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_full(
    boxes: &[f32],
    scores: &[f32],
    nc: usize,
    meta: &LetterboxMeta,
    conf: f32,
    max_det: usize,
    labels: &[String],
    filter: Option<&[usize]>,
    agnostic: bool,
    kpts: Option<ExtraKpts<'_>>,
) -> Vec<Detection> {
    if nc == 0 || max_det == 0 || !boxes.len().is_multiple_of(4) {
        return Vec::new();
    }
    let anchors = boxes.len() / 4;
    if scores.len() != anchors * nc {
        return Vec::new();
    }
    if let Some(ref ek) = kpts
        && (ek.kpts == 0 || ek.kpt_dim < 2 || ek.raw.len() != anchors * ek.kpts * ek.kpt_dim)
    {
        return Vec::new();
    }
    let k = max_det.min(anchors);

    let winners: Vec<(usize, usize, f32)> = if agnostic {
        let mut bests: Vec<(usize, usize, f32)> = Vec::new();
        for a in 0..anchors {
            let mut best = (0usize, f32::NEG_INFINITY);
            for (c, &s) in scores[a * nc..(a + 1) * nc].iter().enumerate() {
                if s > best.1 {
                    best = (c, s);
                }
            }
            if best.1 > conf {
                bests.push((a, best.0, best.1));
            }
        }
        bests.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        bests.truncate(k);
        bests
    } else {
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
        stage2.into_iter().map(|(_, a, c, s)| (a, c, s)).collect()
    };

    let mut out = Vec::with_capacity(winners.len());
    for (a, c, score) in winners {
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
        let keypoints = kpts.as_ref().map(|ek| {
            let nk = ek.kpts * ek.kpt_dim;
            decode_keypoints(a, &ek.raw[a * nk..(a + 1) * nk], ek.kpts, ek.kpt_dim, meta)
        });
        out.push(Detection {
            label,
            class_id: c,
            confidence: score,
            bbox,
            keypoints,
        });
    }
    out
}
