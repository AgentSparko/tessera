//! COCO labels, OpenCV LetterBox preprocessing, and NMS-free decoding.

use crate::api::{BoundingBox, Detection};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use tessera_bundle::family::mobileclip2::MobileClip2;
use tessera_bundle::family::yolo26::YoloeHeadData;
use tessera_engine::yolo26::{MAX_CLASSES, STRIDES};
use tessera_engine::{Pick, Settings};

/// Fill byte value Ultralytics LetterBox pads with.
const PAD_BYTE: f32 = 114.0 / 255.0;

/// COCO 2017 class labels in Ultralytics index order.
const COCO_LABELS: &str = concat!(
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,",
    "fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,",
    "bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,",
    "sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,",
    "bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,",
    "carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,",
    "laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,",
    "book,clock,vase,scissors,teddy bear,hair drier,toothbrush",
);

/// Returns default labels for `nc` classes.
pub(crate) fn default_labels(nc: usize) -> Vec<String> {
    let coco: Vec<&str> = COCO_LABELS.split(',').collect();
    if nc == coco.len() {
        coco.iter().map(|&s| s.to_string()).collect()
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

/// Refuses more than `MAX_CLASSES` labels.
pub(crate) fn check_classes(n: usize) -> Result<(), String> {
    match n > MAX_CLASSES as usize {
        true => Err(format!("too many classes: {n} exceeds max {MAX_CLASSES}")),
        false => Ok(()),
    }
}

/// A map that drops its oldest-used entry at `cap`.
pub(crate) struct Lru<K, V> {
    map: HashMap<K, V>,
    order: VecDeque<K>,
}

impl<K: Hash + Eq + Clone, V> Lru<K, V> {
    pub(crate) fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn touch(&mut self, key: &K) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
    }

    /// The value for `key`. The key becomes the newest.
    pub(crate) fn get(&mut self, key: &K) -> Option<&mut V> {
        if self.map.contains_key(key) {
            self.touch(key);
        }
        self.map.get_mut(key)
    }

    /// The value for `key`, with no change to the order.
    pub(crate) fn peek(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    /// Drops old entries outside `keep` while `free()` is below `need`.
    pub(crate) fn make_room(&mut self, need: u64, keep: &[K], free: impl Fn() -> u64) {
        let mut at = 0;
        while at < self.order.len() && free() < need {
            if keep.contains(&self.order[at]) {
                at += 1;
                continue;
            }
            let old = self.order.remove(at).expect("index is in range");
            self.map.remove(&old);
        }
    }

    /// Drops the oldest entry. Gives its key.
    pub(crate) fn pop_oldest(&mut self) -> Option<K> {
        let old = self.order.pop_front()?;
        self.map.remove(&old);
        Some(old)
    }

    /// Adds `key` as newest.
    pub(crate) fn insert(&mut self, key: K, value: V) {
        self.touch(&key);
        self.map.insert(key, value);
    }
}

/// Splits comma-separated label strings, trims, and deduplicates in order.
pub(crate) fn clean_labels(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw {
        for part in item.split(',') {
            let s = part.trim();
            if !s.is_empty() && !out.iter().any(|x| x == s) {
                out.push(s.to_string());
            }
        }
    }
    out
}

/// Host bytes of `vecs`.
fn bytes<'a>(vecs: impl IntoIterator<Item = &'a Vec<f32>>) -> u64 {
    let mut total = 0;
    for v in vecs {
        total += (v.len() * size_of::<f32>()) as u64;
    }
    total
}

/// Prompt embeddings, kept while `free` host bytes hold more.
pub(crate) struct EmbedCache {
    lru: Lru<String, Vec<f32>>,
    free: fn() -> u64,
}

impl EmbedCache {
    pub(crate) fn new(free: fn() -> u64) -> Self {
        Self {
            lru: Lru::new(),
            free,
        }
    }

    pub(crate) fn get_or_encode(
        &mut self,
        labels: &[String],
        mut encode: impl FnMut(&[&str]) -> Result<Vec<Vec<f32>>, String>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut missing: Vec<String> = Vec::new();
        for label in labels {
            if self.lru.get(label).is_none() && !missing.contains(label) {
                missing.push(label.clone());
            }
        }
        if !missing.is_empty() {
            let refs: Vec<&str> = missing.iter().map(String::as_str).collect();
            let raw = encode(&refs)?;
            if raw.len() != missing.len() {
                return Err(format!(
                    "encoder returned {} embeddings for {} labels",
                    raw.len(),
                    missing.len()
                ));
            }
            self.lru.make_room(bytes(&raw), labels, self.free);
            for (label, vec) in missing.into_iter().zip(raw) {
                self.lru.insert(label, vec);
            }
        }
        let mut out = Vec::with_capacity(labels.len());
        for label in labels {
            let vec = self
                .lru
                .peek(label)
                .ok_or_else(|| format!("missing cached embedding for {label:?}"))?;
            out.push(vec.clone());
        }
        Ok(out)
    }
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
) -> Result<Vec<Detection>, String> {
    let anchors = boxes.len() / 4;
    if !boxes.len().is_multiple_of(4) || scores.len() != anchors * nc {
        let (b, s) = (boxes.len(), scores.len());
        return Err(format!("{b} box and {s} score values for {nc} classes"));
    }
    if let Some(ref ek) = kpts
        && (ek.kpts == 0 || ek.kpt_dim < 2 || ek.raw.len() != anchors * ek.kpts * ek.kpt_dim)
    {
        let (n, k, d) = (ek.raw.len(), ek.kpts, ek.kpt_dim);
        return Err(format!(
            "{n} keypoint values for {anchors} anchors of {k}x{d}"
        ));
    }
    if nc == 0 || max_det == 0 {
        return Ok(Vec::new());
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
    Ok(out)
}

pub(super) type FusedLevels = [(Vec<f32>, Vec<f32>); 3];
pub(super) type ResolvedPrompts = (FusedLevels, Vec<String>, Option<Vec<usize>>);
pub(super) type SharedBank = Rc<RefCell<PromptBank>>;

/// Shared CPU MobileCLIP2 encoder and LRU-cached YOLOE prompt projections.
pub(super) struct PromptBank {
    head: YoloeHeadData,
    clip: MobileClip2,
    pub(super) default_labels: Vec<String>,
    default_fused: FusedLevels,
    embeds: EmbedCache,
    fused: Lru<Vec<String>, FusedLevels>,
}

impl PromptBank {
    pub(super) fn open(
        model_path: &Path,
        head: YoloeHeadData,
        clip_path: Option<&Path>,
        classes: &[String],
    ) -> Result<Self, String> {
        let clip_src = find_clip(model_path, clip_path)?;
        let cpu = Settings {
            backend: Pick::Cpu,
            ..Settings::default()
        };
        let clip = MobileClip2::open(&clip_src, None, &cpu)
            .map_err(|e| format!("open MobileCLIP2 {}: {e}", clip_src.display()))?;
        let cleaned = clean_labels(classes);
        let default_labels = if cleaned.is_empty() {
            default_labels(80)
        } else {
            cleaned
        };
        check_classes(default_labels.len())?;
        let mut bank = Self {
            head,
            clip,
            default_labels: default_labels.clone(),
            default_fused: Default::default(),
            embeds: EmbedCache::new(tessera_engine::sizer::host_headroom),
            fused: Lru::new(),
        };
        if !tessera_engine::sizer::counting() {
            let tpes = bank.encode_labels(&default_labels)?;
            bank.default_fused = bank.head.fuse_prompts(&tpes).map_err(|e| e.to_string())?;
        }
        Ok(bank)
    }

    fn encode_labels(&mut self, labels: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let clip = &mut self.clip;
        let reprta = &self.head.reprta;
        self.embeds.get_or_encode(labels, |refs| {
            let raw = clip.encode(refs).map_err(|e| e.to_string())?;
            let Some(r) = reprta else {
                return Ok(raw);
            };
            raw.iter()
                .map(|v| {
                    if v.len() != r.dim {
                        return Err(format!(
                            "CLIP dim {} does not match RepRTA {}",
                            v.len(),
                            r.dim
                        ));
                    }
                    Ok(r.apply(v))
                })
                .collect()
        })
    }

    fn fuse_cached(&mut self, labels: &[String]) -> Result<FusedLevels, String> {
        let key = labels.to_vec();
        if let Some(hit) = self.fused.get(&key) {
            return Ok(hit.clone());
        }
        let tpes = self.encode_labels(labels)?;
        let fused = self.head.fuse_prompts(&tpes).map_err(|e| e.to_string())?;
        let need = bytes(fused.iter().flat_map(|(w, b)| [w, b]));
        let free = tessera_engine::sizer::host_headroom;
        self.fused.make_room(need, &[], free);
        self.fused.insert(key, fused.clone());
        Ok(fused)
    }

    pub(super) fn resolve(
        &mut self,
        requested: Option<&[String]>,
    ) -> Result<ResolvedPrompts, String> {
        let labels = requested.map(clean_labels).unwrap_or_default();
        let known = resolve_classes(Some(&labels), &self.default_labels);
        if labels.is_empty() || matches!(known, Ok(Some(_))) {
            let (fused, labels) = (self.default_fused.clone(), self.default_labels.clone());
            return Ok((fused, labels, known.ok().flatten()));
        }
        if labels.iter().all(|s| s.parse::<usize>().is_ok()) {
            known?;
        }
        check_classes(labels.len())?;
        let fused = self.fuse_cached(&labels)?;
        Ok((fused, labels, None))
    }
}

fn find_clip(model_path: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    };
    for name in ["mobileclip2_b.ts", "open_clip_model.safetensors", "clip"] {
        let p = dir.join(name);
        if p.exists() {
            return Ok(p);
        }
    }
    Err("YOLOE requires MobileCLIP2 weights: pass --clip <path> or set [weights.extra].clip".into())
}
