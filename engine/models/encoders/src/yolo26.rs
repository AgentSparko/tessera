//! Ultralytics YOLO26 object detector graph (`yolo26{n,s,m,l,x}`).

pub use crate::yolo26_heads::{MAX_CLASSES, PoseConfig, YoloeConfig, program_pose, program_yoloe};
use tessera_models_core::keys::Keys;
use tessera_trace::DimName::Seqs;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Linear, Model, PathSeg, Port,
    Role, Tensor, Vector, Weights,
};

/// Neighbours a 3x3 convolution reads.
pub const TAPS: u64 = 9;
/// Neighbours a separable 5-tap max pool reads.
pub(crate) const POOL_TAPS: u64 = 5;
/// Most pixels per image. Ids stay below the `u32::MAX` pad.
pub const MAX_PIXELS: u64 = u32::MAX as u64;
/// Number of precomputed index tables the graph reads.
pub(crate) const ID_PORTS: usize = 11;
/// Feature pyramid strides for P3, P4, and P5.
pub const STRIDES: [u64; 3] = [8, 16, 32];

/// Official YOLO26 compound scale presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    N,
    S,
    M,
    L,
    X,
}

impl Scale {
    /// Parses a scale letter (`n`, `s`, `m`, `l`, `x`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "n" => Some(Self::N),
            "s" => Some(Self::S),
            "m" => Some(Self::M),
            "l" => Some(Self::L),
            "x" => Some(Self::X),
            _ => None,
        }
    }

    /// Scale letter in lowercase.
    pub fn tag(self) -> &'static str {
        match self {
            Self::N => "n",
            Self::S => "s",
            Self::M => "m",
            Self::L => "l",
            Self::X => "x",
        }
    }

    /// `(depth, width, max_channels, c3k_early)` from `yolo26.yaml`.
    pub fn factors(self) -> (f32, f32, u64, bool) {
        match self {
            Self::N => (0.50, 0.25, 1024, false),
            Self::S => (0.50, 0.50, 1024, false),
            Self::M => (0.50, 1.00, 512, true),
            Self::L => (1.00, 1.00, 512, true),
            Self::X => (1.00, 1.50, 512, true),
        }
    }

    /// Scales base channels, rounded up to multiples of 8.
    pub fn ch(self, base: u64) -> u64 {
        let (_, width, max_ch, _) = self.factors();
        let raw = (base.min(max_ch) as f32) * width;
        ((raw / 8.0).ceil() as u64) * 8
    }

    /// Scales a module repeat count.
    pub fn rep(self, n: u64) -> usize {
        if n <= 1 {
            return n as usize;
        }
        let (depth, _, _, _) = self.factors();
        ((n as f32 * depth).round() as usize).max(1)
    }

    /// Whether early backbone stages 2 and 4 use C3k blocks.
    pub fn c3k_early(self) -> bool {
        self.factors().3
    }
}

/// Geometry and variant configuration for a YOLO26 graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub scale: Scale,
    pub nc: u64,
    pub img_h: u64,
    pub img_w: u64,
    pub max_seqs: u64,
    pub end2end: bool,
}

impl Config {
    /// Standard square COCO preset for `scale` at `imgsz`.
    pub fn preset(scale: Scale, imgsz: u64) -> Self {
        Self {
            scale,
            nc: 80,
            img_h: imgsz,
            img_w: imgsz,
            max_seqs: 1,
            end2end: true,
        }
    }

    /// Reads a YOLO26 config from `config.json` keys.
    pub fn read(k: &mut Keys, imgsz: u64, max_seqs: u64) -> Self {
        let tag: String = k.or(&["scale"], "n".into());
        let scale = Scale::parse(&tag).unwrap_or_else(|| {
            k.misfit("scale", format!("unknown YOLO26 scale {tag:?}"));
            Scale::N
        });
        let nc: u64 = k.or(&["nc"], 80);
        let end2end: bool = k.or(&["end2end"], true);
        Self {
            scale,
            nc,
            img_h: imgsz,
            img_w: imgsz,
            max_seqs,
            end2end,
        }
    }

    /// Pyramid spatial shapes `(h, w)` for P0 through P5.
    pub fn levels(&self) -> [(u64, u64); 6] {
        [
            (self.img_h, self.img_w),
            (self.img_h / 2, self.img_w / 2),
            (self.img_h / 4, self.img_w / 4),
            (self.img_h / 8, self.img_w / 8),
            (self.img_h / 16, self.img_w / 16),
            (self.img_h / 32, self.img_w / 32),
        ]
    }

    /// Output channels of P3, P4, and P5 feature maps.
    pub fn head_ch(&self) -> [u64; 3] {
        [self.scale.ch(256), self.scale.ch(512), self.scale.ch(1024)]
    }

    /// Total anchor count across P3, P4, and P5.
    pub fn anchors(&self) -> u64 {
        let lv = self.levels();
        lv[3].0 * lv[3].1 + lv[4].0 * lv[4].1 + lv[5].0 * lv[5].1
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![Dim::bounded(Seqs, self.max_seqs)]
    }
}

/// Precomputed spatial index tables required by a YOLO26 launch.
pub struct SpatialIds {
    pub tables: Vec<(Vec<usize>, Vec<u32>)>,
}

/// Generates all 11 spatial index tables for `(h, w)`.
pub fn spatial_ids(img_h: u64, img_w: u64) -> Result<SpatialIds, String> {
    let pixels = img_h.checked_mul(img_w);
    if pixels.is_none_or(|n| n > MAX_PIXELS) {
        return Err(format!("{img_h}x{img_w} pixel ids reach the u32::MAX pad"));
    }
    let lv = [
        (img_h, img_w),
        (img_h / 2, img_w / 2),
        (img_h / 4, img_w / 4),
        (img_h / 8, img_w / 8),
        (img_h / 16, img_w / 16),
        (img_h / 32, img_w / 32),
    ];
    let mut tables = Vec::with_capacity(ID_PORTS);
    for &(h, w) in &lv[..5] {
        tables.push(conv3x3_ids(h, w, 2)?);
    }
    for &(h, w) in &lv[2..] {
        tables.push(conv3x3_ids(h, w, 1)?);
    }
    tables.push(pool5_ids(lv[5].0, lv[5].1, false)?);
    tables.push(pool5_ids(lv[5].0, lv[5].1, true)?);
    Ok(SpatialIds { tables })
}

/// An empty host-reserved id table of `rows` by `taps`.
fn id_table(rows: u64, taps: u64) -> Result<(Vec<usize>, Vec<u32>), String> {
    let too_big = || format!("{rows}x{taps} id table does not fit host memory");
    let len = rows.checked_mul(taps).ok_or_else(too_big)?;
    let len = usize::try_from(len).map_err(|_| too_big())?;
    let mut ids = Vec::new();
    ids.try_reserve_exact(len).map_err(|_| too_big())?;
    Ok((vec![rows as usize, taps as usize], ids))
}

/// 3x3 zero-padded convolution neighbour table (`u32::MAX` out of bounds).
pub(crate) fn conv3x3_ids(
    in_h: u64,
    in_w: u64,
    stride: u64,
) -> Result<(Vec<usize>, Vec<u32>), String> {
    let (out_h, out_w) = (in_h / stride, in_w / stride);
    let rows = out_h
        .checked_mul(out_w)
        .ok_or("id table rows overflow u64")?;
    let (shape, mut ids) = id_table(rows, TAPS)?;
    for oy in 0..out_h {
        for ox in 0..out_w {
            for ky in 0..3isize {
                let iy = (oy * stride) as isize + ky - 1;
                for kx in 0..3isize {
                    let ix = (ox * stride) as isize + kx - 1;
                    let valid = iy >= 0 && iy < in_h as isize && ix >= 0 && ix < in_w as isize;
                    let id = if valid {
                        (iy as u64 * in_w + ix as u64) as u32
                    } else {
                        u32::MAX
                    };
                    ids.push(id);
                }
            }
        }
    }
    Ok((shape, ids))
}

/// Clamped 1x5 or 5x1 neighbour table for 5x5 pooling.
fn pool5_ids(h: u64, w: u64, vertical: bool) -> Result<(Vec<usize>, Vec<u32>), String> {
    let rows = h.checked_mul(w).ok_or("id table rows overflow u64")?;
    let (shape, mut ids) = id_table(rows, POOL_TAPS)?;
    for y in 0..h {
        for x in 0..w {
            for d in -2isize..=2 {
                let (ny, nx) = if vertical {
                    ((y as isize + d).clamp(0, h as isize - 1) as u64, x)
                } else {
                    (y, (x as isize + d).clamp(0, w as isize - 1) as u64)
                };
                ids.push((ny * w + nx) as u32);
            }
        }
    }
    Ok((shape, ids))
}

/// Path cursor declaring weights with exact Ultralytics dotted paths.
pub(crate) struct At<'a> {
    m: &'a Model,
    path: Vec<PathSeg>,
}

impl<'a> At<'a> {
    pub(crate) fn root(m: &'a Model) -> Self {
        Self {
            m,
            path: Vec::new(),
        }
    }

    pub(crate) fn sub(&self, parts: &[&str]) -> Self {
        let mut path = self.path.clone();
        for p in parts {
            path.push(match p.parse::<u32>() {
                Ok(i) => PathSeg::Index(i),
                Err(_) => PathSeg::Field((*p).into()),
            });
        }
        Self { m: self.m, path }
    }

    fn leaf<W: Weights>(&self, name: &str, shape: &[u64]) -> W {
        let shape: Vec<DimExpr> = shape.iter().map(|&n| n.into()).collect();
        W::declare(self.m, &mut self.sub(&[name]).path, &shape)
    }

    /// Declares a BN-folded `Conv` (`conv.weight`, `conv.bias`).
    pub(crate) fn conv(&self, k: u64, cin: u64, cout: u64, act: bool) -> Conv {
        let at = self.sub(&["conv"]);
        Conv {
            weight: at.leaf("weight", &[cin * k * k, cout]),
            bias: at.leaf("bias", &[cout]),
            act,
        }
    }

    /// Declares a plain biased `nn.Conv2d` (`weight`, `bias`).
    pub(crate) fn conv_raw(&self, k: u64, cin: u64, cout: u64) -> Conv {
        Conv {
            weight: self.leaf("weight", &[cin * k * k, cout]),
            bias: self.leaf("bias", &[cout]),
            act: false,
        }
    }

    /// Declares a BN-folded 3x3 depthwise `DWConv`.
    pub(crate) fn dwconv(&self, ch: u64, act: bool) -> DwConv {
        let at = self.sub(&["conv"]);
        DwConv {
            weight: at.leaf("weight", &[TAPS, ch]),
            bias: at.leaf("bias", &[ch]),
            act,
        }
    }
}

/// Fused convolution (`1x1` or `3x3`) with optional SiLU.
pub(crate) struct Conv {
    pub(crate) weight: Linear,
    pub(crate) bias: Vector,
    pub(crate) act: bool,
}

/// Fused 3x3 depthwise convolution with optional SiLU.
pub(crate) struct DwConv {
    pub(crate) weight: Embed,
    pub(crate) bias: Vector,
    pub(crate) act: bool,
}

/// Two-conv residual bottleneck block.
pub(crate) struct Bottleneck {
    pub(crate) cv1: Conv,
    pub(crate) cv2: Conv,
    pub(crate) add: bool,
    pub(crate) c_in: u64,
    pub(crate) c_mid: u64,
}

/// CSP block with two internal bottlenecks.
pub(crate) struct C3k {
    pub(crate) cv1: Conv,
    pub(crate) cv2: Conv,
    pub(crate) cv3: Conv,
    pub(crate) m: [Bottleneck; 2],
}

/// Multi-head self-attention with 3x3 depthwise positional encoding.
pub(crate) struct Attention {
    pub(crate) qkv: Conv,
    pub(crate) proj: Conv,
    pub(crate) pe: DwConv,
    pub(crate) dim: u64,
    pub(crate) heads: u64,
    pub(crate) head_dim: u64,
    pub(crate) key_dim: u64,
    pub(crate) scale: f32,
}

/// Position-sensitive attention block with residual FFN.
pub(crate) struct PsaBlock {
    pub(crate) attn: Attention,
    pub(crate) ffn0: Conv,
    pub(crate) ffn1: Conv,
    pub(crate) add: bool,
}

/// Inner branch of a `C3k2` stage.
pub(crate) enum C3k2Branch {
    Bottleneck(Bottleneck),
    C3k(C3k),
    Attn(Bottleneck, PsaBlock),
}

/// Generalized CSP block (`C3k2`).
pub(crate) struct C3k2 {
    pub(crate) cv1: Conv,
    pub(crate) cv2: Conv,
    pub(crate) m: Vec<C3k2Branch>,
    pub(crate) c: u64,
}

/// Spatial Pyramid Pooling Fast with residual shortcut.
pub(crate) struct Sppf {
    pub(crate) cv1: Conv,
    pub(crate) cv2: Conv,
}

/// Cross-stage partial attention block (`C2PSA`).
pub(crate) struct C2Psa {
    pub(crate) cv1: Conv,
    pub(crate) cv2: Conv,
    pub(crate) m: Vec<PsaBlock>,
    pub(crate) c: u64,
}

/// YOLO26 backbone (`model.0` .. `model.10`).
pub(crate) struct Backbone {
    pub(crate) l0: Conv,
    pub(crate) l1: Conv,
    pub(crate) l2: C3k2,
    pub(crate) l3: Conv,
    pub(crate) l4: C3k2,
    pub(crate) l5: Conv,
    pub(crate) l6: C3k2,
    pub(crate) l7: Conv,
    pub(crate) l8: C3k2,
    pub(crate) l9: Sppf,
    pub(crate) l10: C2Psa,
}

/// YOLO26 FPN+PAN neck (`model.11` .. `model.22`).
pub(crate) struct Neck {
    pub(crate) l13: C3k2,
    pub(crate) l16: C3k2,
    pub(crate) l17: Conv,
    pub(crate) l19: C3k2,
    pub(crate) l20: Conv,
    pub(crate) l22: C3k2,
}

/// Box regression tower for one pyramid level.
pub(crate) struct BoxTower {
    pub(crate) c0: Conv,
    pub(crate) c1: Conv,
    pub(crate) c2: Conv,
    pub(crate) cin: u64,
    pub(crate) mid: u64,
}

/// Depthwise-separable classification tower for one pyramid level.
pub(crate) struct ClsTower {
    pub(crate) d0: DwConv,
    pub(crate) p0: Conv,
    pub(crate) d1: DwConv,
    pub(crate) p1: Conv,
    pub(crate) out: Conv,
}

/// End-to-end detection head (`model.23`).
pub(crate) struct DetectHead {
    pub(crate) cv2: [BoxTower; 3],
    pub(crate) cv3: [ClsTower; 3],
    pub(crate) nc: u64,
}

/// Complete YOLO26 detector weights.
pub(crate) struct Yolo26 {
    pub(crate) backbone: Backbone,
    pub(crate) neck: Neck,
    pub(crate) head: DetectHead,
}

pub(crate) fn shape(dims: &[u64]) -> Vec<DimExpr> {
    std::iter::once(Seqs.into())
        .chain(dims.iter().map(|&n| n.into()))
        .collect()
}

fn decl_bottleneck(at: &At<'_>, c: u64, e_num: u64, e_den: u64) -> Bottleneck {
    let mid = c * e_num / e_den;
    Bottleneck {
        cv1: at.sub(&["cv1"]).conv(3, c, mid, true),
        cv2: at.sub(&["cv2"]).conv(3, mid, c, true),
        add: true,
        c_in: c,
        c_mid: mid,
    }
}

fn decl_c3k(at: &At<'_>, c: u64) -> C3k {
    let mid = c / 2;
    let m0 = decl_bottleneck(&at.sub(&["m", "0"]), mid, 1, 1);
    let m1 = decl_bottleneck(&at.sub(&["m", "1"]), mid, 1, 1);
    C3k {
        cv1: at.sub(&["cv1"]).conv(1, c, mid, true),
        cv2: at.sub(&["cv2"]).conv(1, c, mid, true),
        cv3: at.sub(&["cv3"]).conv(1, 2 * mid, c, true),
        m: [m0, m1],
    }
}

fn decl_psa(at: &At<'_>, dim: u64) -> PsaBlock {
    let heads = (dim / 64).max(1);
    let head_dim = dim / heads;
    let key_dim = head_dim / 2;
    let qkv_out = dim + 2 * key_dim * heads;
    let attn_at = at.sub(&["attn"]);
    let attn = Attention {
        qkv: attn_at.sub(&["qkv"]).conv(1, dim, qkv_out, false),
        proj: attn_at.sub(&["proj"]).conv(1, dim, dim, false),
        pe: attn_at.sub(&["pe"]).dwconv(dim, false),
        dim,
        heads,
        head_dim,
        key_dim,
        scale: (key_dim as f32).powf(-0.5),
    };
    let ffn = at.sub(&["ffn"]);
    PsaBlock {
        attn,
        ffn0: ffn.sub(&["0"]).conv(1, dim, dim * 2, true),
        ffn1: ffn.sub(&["1"]).conv(1, dim * 2, dim, false),
        add: true,
    }
}

fn decl_c3k2(
    at: &At<'_>,
    (cin, cout): (u64, u64),
    n: usize,
    c3k: bool,
    e: (u64, u64),
    attn: bool,
) -> C3k2 {
    let c = cout * e.0 / e.1;
    let mut m = Vec::with_capacity(n);
    for i in 0..n {
        let sub = at.sub(&["m", &i.to_string()]);
        let branch = if attn {
            let b = decl_bottleneck(&sub.sub(&["0"]), c, 1, 2);
            let p = decl_psa(&sub.sub(&["1"]), c);
            C3k2Branch::Attn(b, p)
        } else if c3k {
            C3k2Branch::C3k(decl_c3k(&sub, c))
        } else {
            C3k2Branch::Bottleneck(decl_bottleneck(&sub, c, 1, 2))
        };
        m.push(branch);
    }
    C3k2 {
        cv1: at.sub(&["cv1"]).conv(1, cin, 2 * c, true),
        cv2: at.sub(&["cv2"]).conv(1, (2 + n as u64) * c, cout, true),
        m,
        c,
    }
}

/// Declares backbone and neck weights under `model.*`.
pub(crate) fn decl_features(m: &Model, cfg: &Config) -> (Backbone, Neck) {
    let s = cfg.scale;
    let (c1, c2, c3, c4, c5) = (s.ch(64), s.ch(128), s.ch(256), s.ch(512), s.ch(1024));
    let n2 = s.rep(2);
    let early = s.c3k_early();
    let root = At::root(m).sub(&["model"]);

    let l9_at = root.sub(&["9"]);
    let l10_at = root.sub(&["10"]);
    let l10_c = c5 / 2;
    let l10_m = (0..n2)
        .map(|i| decl_psa(&l10_at.sub(&["m", &i.to_string()]), l10_c))
        .collect();

    let backbone = Backbone {
        l0: root.sub(&["0"]).conv(3, 3, c1, true),
        l1: root.sub(&["1"]).conv(3, c1, c2, true),
        l2: decl_c3k2(&root.sub(&["2"]), (c2, c3), n2, early, (1, 4), false),
        l3: root.sub(&["3"]).conv(3, c3, c3, true),
        l4: decl_c3k2(&root.sub(&["4"]), (c3, c4), n2, early, (1, 4), false),
        l5: root.sub(&["5"]).conv(3, c4, c4, true),
        l6: decl_c3k2(&root.sub(&["6"]), (c4, c4), n2, true, (1, 2), false),
        l7: root.sub(&["7"]).conv(3, c4, c5, true),
        l8: decl_c3k2(&root.sub(&["8"]), (c5, c5), n2, true, (1, 2), false),
        l9: Sppf {
            cv1: l9_at.sub(&["cv1"]).conv(1, c5, c5 / 2, false),
            cv2: l9_at.sub(&["cv2"]).conv(1, (c5 / 2) * 4, c5, true),
        },
        l10: C2Psa {
            cv1: l10_at.sub(&["cv1"]).conv(1, c5, c5, true),
            cv2: l10_at.sub(&["cv2"]).conv(1, c5, c5, true),
            m: l10_m,
            c: l10_c,
        },
    };
    let neck = Neck {
        l13: decl_c3k2(&root.sub(&["13"]), (c5 + c4, c4), n2, true, (1, 2), false),
        l16: decl_c3k2(&root.sub(&["16"]), (c4 + c4, c3), n2, true, (1, 2), false),
        l17: root.sub(&["17"]).conv(3, c3, c3, true),
        l19: decl_c3k2(&root.sub(&["19"]), (c3 + c4, c4), n2, true, (1, 2), false),
        l20: root.sub(&["20"]).conv(3, c4, c4, true),
        l22: decl_c3k2(&root.sub(&["22"]), (c4 + c5, c5), 1, true, (1, 2), true),
    };
    (backbone, neck)
}

/// Declares box regression towers under `model.23`.
pub(crate) fn decl_cv2(root: &At<'_>, cfg: &Config) -> [BoxTower; 3] {
    let ch = cfg.head_ch();
    let c2 = 16u64.max(ch[0] / 4).max(4);
    let p2 = if cfg.end2end { "one2one_cv2" } else { "cv2" };
    std::array::from_fn(|i| {
        let at = root.sub(&[p2, &i.to_string()]);
        BoxTower {
            c0: at.sub(&["0"]).conv(3, ch[i], c2, true),
            c1: at.sub(&["1"]).conv(3, c2, c2, true),
            c2: at.sub(&["2"]).conv_raw(1, c2, 4),
            cin: ch[i],
            mid: c2,
        }
    })
}

/// Declares the YOLO26 detection head under `model.23`.
pub(crate) fn decl_head(m: &Model, cfg: &Config) -> DetectHead {
    let ch = cfg.head_ch();
    let nc = cfg.nc;
    let c3 = ch[0].max(nc.min(100));
    let root = At::root(m).sub(&["model", "23"]);
    let p3 = if cfg.end2end { "one2one_cv3" } else { "cv3" };
    let cv2 = decl_cv2(&root, cfg);
    let cv3 = std::array::from_fn(|i| {
        let at = root.sub(&[p3, &i.to_string()]);
        ClsTower {
            d0: at.sub(&["0", "0"]).dwconv(ch[i], true),
            p0: at.sub(&["0", "1"]).conv(1, ch[i], c3, true),
            d1: at.sub(&["1", "0"]).dwconv(c3, true),
            p1: at.sub(&["1", "1"]).conv(1, c3, c3, true),
            out: at.sub(&["2"]).conv_raw(1, c3, nc),
        }
    });
    DetectHead { cv2, cv3, nc }
}

/// Declares the full YOLO26 weight tree.
pub(crate) fn declare(m: &Model, cfg: &Config) -> Yolo26 {
    let (backbone, neck) = decl_features(m, cfg);
    let head = decl_head(m, cfg);
    Yolo26 {
        backbone,
        neck,
        head,
    }
}

impl Conv {
    /// Applies a 1x1 convolution.
    pub(crate) fn apply_1x1(&self, x: &Tensor) -> Tensor {
        let y = x.matmul(&self.weight).add_vector(&self.bias);
        if self.act { y.act(Act::Silu) } else { y }
    }

    /// Applies a 3x3 convolution via `Near` gather.
    pub(crate) fn apply_3x3(&self, x: &Tensor, ids: &Tensor, out_px: u64, cin: u64) -> Tensor {
        let near = x.permute(&[1, 0, 2]).gather(ids).permute(&[2, 0, 1, 3]);
        self.apply_1x1(&near.reshape(shape(&[out_px, TAPS * cin])))
    }
}

impl DwConv {
    /// Applies a 3x3 depthwise convolution.
    pub(crate) fn apply(&self, x: &Tensor, ids: &Tensor) -> Tensor {
        let near = x.permute(&[1, 0, 2]).gather(ids).permute(&[2, 0, 1, 3]);
        let sum = near.mul(self.weight.stored()).mean(2).scale(TAPS as f32);
        let y = sum.add_vector(&self.bias);
        if self.act { y.act(Act::Silu) } else { y }
    }
}

impl Bottleneck {
    fn apply(&self, x: &Tensor, ids: &Tensor, px: u64) -> Tensor {
        let h = self.cv1.apply_3x3(x, ids, px, self.c_in);
        let h = self.cv2.apply_3x3(&h, ids, px, self.c_mid);
        if self.add { x.add(&h) } else { h }
    }
}

impl C3k {
    fn apply(&self, x: &Tensor, ids: &Tensor, px: u64) -> Tensor {
        let mut h = self.cv1.apply_1x1(x);
        for b in &self.m {
            h = b.apply(&h, ids, px);
        }
        let side = self.cv2.apply_1x1(x);
        self.cv3.apply_1x1(&h.concat(&side))
    }
}

impl Attention {
    fn apply(&self, x: &Tensor, ids: &Tensor, px: u64) -> Tensor {
        let (h, kd, hd) = (self.heads, self.key_dim, self.head_dim);
        let qkv = self.qkv.apply_1x1(x).reshape(shape(&[px, h, 2 * kd + hd]));
        let q = qkv.slice(3, 0, kd).permute(&[0, 2, 1, 3]);
        let k = qkv.slice(3, kd, kd).permute(&[0, 2, 1, 3]);
        let v = qkv.slice(3, 2 * kd, hd);
        let scores = q.scale(self.scale).matmul_rows(&k).softmax();
        let v_t = v.permute(&[0, 2, 3, 1]);
        let attn = scores
            .matmul_rows(&v_t)
            .permute(&[0, 2, 1, 3])
            .reshape(shape(&[px, self.dim]));
        let pe = self.pe.apply(&v.reshape(shape(&[px, self.dim])), ids);
        self.proj.apply_1x1(&attn.add(&pe))
    }
}

impl PsaBlock {
    fn apply(&self, x: &Tensor, ids: &Tensor, px: u64) -> Tensor {
        let a = self.attn.apply(x, ids, px);
        let x = if self.add { x.add(&a) } else { a };
        let f = self.ffn1.apply_1x1(&self.ffn0.apply_1x1(&x));
        if self.add { x.add(&f) } else { f }
    }
}

impl C3k2 {
    fn apply(&self, x: &Tensor, ids: &Tensor, px: u64) -> Tensor {
        let split = self.cv1.apply_1x1(x);
        let mut cur = split.slice(2, self.c, self.c);
        let mut acc = split;
        for branch in &self.m {
            cur = match branch {
                C3k2Branch::Bottleneck(b) => b.apply(&cur, ids, px),
                C3k2Branch::C3k(c3) => c3.apply(&cur, ids, px),
                C3k2Branch::Attn(b, p) => {
                    let h = b.apply(&cur, ids, px);
                    p.apply(&h, ids, px)
                }
            };
            acc = acc.concat(&cur);
        }
        self.cv2.apply_1x1(&acc)
    }
}

/// Separable 5x5 max pool using clamped 1x5 and 5x1 tables.
fn maxpool5x5(x: &Tensor, pool_h: &Tensor, pool_v: &Tensor) -> Tensor {
    let h = x
        .permute(&[1, 0, 2])
        .gather(pool_h)
        .permute(&[2, 0, 1, 3])
        .max_axis(2);
    h.permute(&[1, 0, 2])
        .gather(pool_v)
        .permute(&[2, 0, 1, 3])
        .max_axis(2)
}

impl Sppf {
    fn apply(&self, x: &Tensor, pool_h: &Tensor, pool_v: &Tensor) -> Tensor {
        let y0 = self.cv1.apply_1x1(x);
        let y1 = maxpool5x5(&y0, pool_h, pool_v);
        let y2 = maxpool5x5(&y1, pool_h, pool_v);
        let y3 = maxpool5x5(&y2, pool_h, pool_v);
        let cat = y0.concat(&y1).concat(&y2).concat(&y3);
        let out = self.cv2.apply_1x1(&cat);
        x.add(&out)
    }
}

impl C2Psa {
    fn apply(&self, x: &Tensor, ids: &Tensor, px: u64) -> Tensor {
        let split = self.cv1.apply_1x1(x);
        let a = split.slice(2, 0, self.c);
        let mut b = split.slice(2, self.c, self.c);
        for block in &self.m {
            b = block.apply(&b, ids, px);
        }
        self.cv2.apply_1x1(&a.concat(&b))
    }
}

/// Nearest-neighbor 2x spatial upsampling on `[Seqs, h*w, c]`.
fn upsample2x(x: &Tensor, h: u64, w: u64, c: u64) -> Tensor {
    let cells = x.reshape(shape(&[h, 1, w, 1, c]));
    let wide = cells.expand(2, 2u64).expand(4, 2u64);
    wide.reshape(shape(&[4 * h * w, c]))
}

/// Runs backbone and neck, returning `[P3, P4, P5]` feature maps.
pub(crate) fn run_features(
    m: &Model,
    cfg: &Config,
    bb: &Backbone,
    neck: &Neck,
    img: &Tensor,
    ids: &[Tensor],
) -> [Tensor; 3] {
    let lv = cfg.levels();
    let px: [u64; 6] = lv.map(|(h, w)| h * w);
    let s = cfg.scale;
    let (c1, c3, c4, c5) = (s.ch(64), s.ch(256), s.ch(512), s.ch(1024));
    let (s2_0, s2_1, s2_2, s2_3, s2_4) = (&ids[0], &ids[1], &ids[2], &ids[3], &ids[4]);
    let (s1_2, s1_3, s1_4, s1_5) = (&ids[5], &ids[6], &ids[7], &ids[8]);
    let (pool_h, pool_v) = (&ids[9], &ids[10]);

    let [f4, f6, f10] = m.composite(Composite::Layer, || {
        let x0 = bb.l0.apply_3x3(img, s2_0, px[1], 3);
        let x1 = bb.l1.apply_3x3(&x0, s2_1, px[2], c1);
        let x2 = bb.l2.apply(&x1, s1_2, px[2]);
        let x3 = bb.l3.apply_3x3(&x2, s2_2, px[3], c3);
        let x4 = bb.l4.apply(&x3, s1_3, px[3]);
        let x5 = bb.l5.apply_3x3(&x4, s2_3, px[4], c4);
        let x6 = bb.l6.apply(&x5, s1_4, px[4]);
        let x7 = bb.l7.apply_3x3(&x6, s2_4, px[5], c4);
        let x8 = bb.l8.apply(&x7, s1_5, px[5]);
        let x9 = bb.l9.apply(&x8, pool_h, pool_v);
        let x10 = bb.l10.apply(&x9, s1_5, px[5]);
        [x4, x6, x10]
    });

    m.composite(Composite::Layer, || {
        let x11 = upsample2x(&f10, lv[5].0, lv[5].1, c5);
        let x13 = neck.l13.apply(&x11.concat(&f6), s1_4, px[4]);
        let x14 = upsample2x(&x13, lv[4].0, lv[4].1, c4);
        let x16 = neck.l16.apply(&x14.concat(&f4), s1_3, px[3]);
        let x17 = neck.l17.apply_3x3(&x16, s2_3, px[4], c3);
        let x19 = neck.l19.apply(&x17.concat(&x13), s1_4, px[4]);
        let x20 = neck.l20.apply_3x3(&x19, s2_4, px[5], c4);
        let x22 = neck.l22.apply(&x20.concat(&f10), s1_5, px[5]);
        [x16, x19, x22]
    })
}

/// Runs the three box regression towers.
pub(crate) fn run_box_towers(
    cfg: &Config,
    cv2: &[BoxTower; 3],
    feats: &[Tensor; 3],
    ids: &[Tensor],
) -> Tensor {
    let lv = cfg.levels();
    let px = [lv[3].0 * lv[3].1, lv[4].0 * lv[4].1, lv[5].0 * lv[5].1];
    let head_ids = [&ids[6], &ids[7], &ids[8]];
    let mut boxes = Vec::with_capacity(3);
    for i in 0..3 {
        let bt = &cv2[i];
        let b = bt.c0.apply_3x3(&feats[i], head_ids[i], px[i], bt.cin);
        let b = bt.c1.apply_3x3(&b, head_ids[i], px[i], bt.mid);
        boxes.push(bt.c2.apply_1x1(&b).reshape(shape(&[px[i] * 4])));
    }
    boxes[0]
        .concat(&boxes[1])
        .concat(&boxes[2])
        .reshape(shape(&[cfg.anchors(), 4]))
}

/// Runs the detection head, returning `(boxes, scores)`.
pub(crate) fn run_head(
    cfg: &Config,
    head: &DetectHead,
    feats: &[Tensor; 3],
    ids: &[Tensor],
) -> (Tensor, Tensor) {
    let lv = cfg.levels();
    let px = [lv[3].0 * lv[3].1, lv[4].0 * lv[4].1, lv[5].0 * lv[5].1];
    let head_ids = [&ids[6], &ids[7], &ids[8]];
    let all_boxes = run_box_towers(cfg, &head.cv2, feats, ids);
    let mut scores = Vec::with_capacity(3);
    for i in 0..3 {
        let ct = &head.cv3[i];
        let c = ct.p0.apply_1x1(&ct.d0.apply(&feats[i], head_ids[i]));
        let c = ct.p1.apply_1x1(&ct.d1.apply(&c, head_ids[i]));
        let c = ct
            .out
            .apply_1x1(&c)
            .act(Act::Sigmoid)
            .reshape(shape(&[px[i] * head.nc]));
        scores.push(c);
    }
    let all_scores = scores[0]
        .concat(&scores[1])
        .concat(&scores[2])
        .reshape(shape(&[cfg.anchors(), head.nc]));
    (all_boxes, all_scores)
}

/// Spatial-index (`0..11`) and image (`11`) entry ports.
pub(crate) fn entry_ports(cfg: &Config) -> Vec<Port> {
    let lv = cfg.levels();
    let mut ports = Vec::with_capacity(1 + ID_PORTS);
    for &(h, w) in &lv[1..] {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    for &(h, w) in &lv[2..] {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    for _ in 0..2 {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(lv[5].0 * lv[5].1).into(), POOL_TAPS.into()],
            DType::U32,
        ));
    }
    ports.push(tessera_models_core::shared::port(
        Role::Tokens,
        shape(&[lv[0].0 * lv[0].1, 3]),
        DType::F32,
    ));
    ports
}

/// Builds the full YOLO26 forward graph.
pub fn program(cfg: &Config) -> Graph {
    let m = Model::new(cfg.dims());
    let model = declare(&m, cfg);
    let entry: [Tensor; 1 + ID_PORTS] = m.entry(
        EntryKind::Forward,
        entry_ports(cfg).try_into().expect("twelve ports"),
    );
    let ids = &entry[..ID_PORTS];
    let img = &entry[ID_PORTS];
    let feats = run_features(&m, cfg, &model.backbone, &model.neck, img, ids);
    let (boxes, scores) = run_head(cfg, &model.head, &feats, ids);
    m.finish([(Role::Logits, &boxes), (Role::Visual, &scores)])
}

tessera_models_core::model_preset!(
    "yolo26",
    small: || program(&Config::preset(Scale::N, 64)),
    forward: |_| program(&Config::preset(Scale::N, 640)),
);
