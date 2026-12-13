//! Pose26 keypoint and YOLOE-26 open-vocabulary YOLO26 heads.

use crate::yolo26::{
    At, BoxTower, Config, Conv, DetectHead, DwConv, ID_PORTS, Scale, decl_cv2, decl_features,
    decl_head, entry_ports, run_box_towers, run_features, run_head, shape,
};
use tessera_trace::{Act, DType, Dim, DimName, EntryKind, Graph, Model, Role, Tensor};

/// Dynamic class-count dimension for open-vocabulary YOLOE-26 prompts.
const CLASSES: DimName = DimName::named("Classes");

/// Maximum dynamic classes per YOLOE-26 launch.
pub const MAX_CLASSES: u64 = 256;

/// Pose26 configuration extending base YOLO26 geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoseConfig {
    pub base: Config,
    pub kpts: u64,
    pub kpt_dim: u64,
    pub c4_raw: u64,
}

impl PoseConfig {
    /// Standard 17-keypoint COCO pose preset for `scale` at `imgsz`.
    pub fn preset(scale: Scale, imgsz: u64) -> Self {
        let mut base = Config::preset(scale, imgsz);
        base.nc = 1;
        let kpts = 17;
        let kpt_dim = 3;
        let c4_raw = (scale.ch(256) / 4).max(kpts * kpt_dim + kpts * 2);
        Self {
            base,
            kpts,
            kpt_dim,
            c4_raw,
        }
    }

    /// Total keypoint output channels (`kpts * kpt_dim`).
    pub fn nk(&self) -> u64 {
        self.kpts * self.kpt_dim
    }

    /// Keypoint tower width padded to a multiple of 32.
    pub fn c4_pad(&self) -> u64 {
        self.c4_raw.next_multiple_of(32)
    }
}

/// Open-vocabulary YOLOE-26 configuration (boxes-only contrastive head).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YoloeConfig {
    pub base: Config,
    pub c3: u64,
    pub max_classes: u64,
}

impl YoloeConfig {
    /// Standard YOLOE-26 preset for `scale` at `imgsz`.
    pub fn preset(scale: Scale, imgsz: u64) -> Self {
        let base = Config::preset(scale, imgsz);
        let c3 = scale.ch(256).max(base.nc.min(100));
        Self {
            base,
            c3,
            max_classes: MAX_CLASSES,
        }
    }
}

/// Keypoint regression tower for one pyramid level.
struct KptTower {
    c0: Conv,
    c1: Conv,
    out: Conv,
    cin: u64,
    mid: u64,
}

/// Pose26 head (`cv2`, `cv3`, `cv4`, `cv4_kpts`).
struct PoseHead {
    detect: DetectHead,
    cv4: [KptTower; 3],
    nk: u64,
}

/// Depthwise-separable pre-contrastive feature tower for YOLOE-26.
struct YoloeClsTower {
    d0: DwConv,
    p0: Conv,
    d1: DwConv,
    p1: Conv,
}

/// YOLOE-26 open-vocab head (`cv2` + pre-contrastive `cv3`).
struct YoloeHead {
    cv2: [BoxTower; 3],
    cv3: [YoloeClsTower; 3],
}

fn decl_pose_head(m: &Model, cfg: &PoseConfig) -> PoseHead {
    let detect = decl_head(m, &cfg.base);
    let ch = cfg.base.head_ch();
    let c4 = cfg.c4_pad();
    let nk = cfg.nk();
    let root = At::root(m).sub(&["model", "23"]);
    let (p4, pk) = if cfg.base.end2end {
        ("one2one_cv4", "one2one_cv4_kpts")
    } else {
        ("cv4", "cv4_kpts")
    };
    let cv4 = std::array::from_fn(|i| {
        let idx = i.to_string();
        let at = root.sub(&[p4, &idx]);
        KptTower {
            c0: at.sub(&["0"]).conv(3, ch[i], c4, true),
            c1: at.sub(&["1"]).conv(3, c4, c4, true),
            out: root.sub(&[pk, &idx]).conv_raw(1, c4, nk),
            cin: ch[i],
            mid: c4,
        }
    });
    PoseHead { detect, cv4, nk }
}

fn run_kpt_towers(cfg: &Config, head: &PoseHead, feats: &[Tensor; 3], ids: &[Tensor]) -> Tensor {
    let lv = cfg.levels();
    let px = [lv[3].0 * lv[3].1, lv[4].0 * lv[4].1, lv[5].0 * lv[5].1];
    let head_ids = [&ids[6], &ids[7], &ids[8]];
    let mut kpts = Vec::with_capacity(3);
    for i in 0..3 {
        let kt = &head.cv4[i];
        let k = kt.c0.apply_3x3(&feats[i], head_ids[i], px[i], kt.cin);
        let k = kt.c1.apply_3x3(&k, head_ids[i], px[i], kt.mid);
        kpts.push(kt.out.apply_1x1(&k).reshape(shape(&[px[i] * head.nk])));
    }
    kpts[0]
        .concat(&kpts[1])
        .concat(&kpts[2])
        .reshape(shape(&[cfg.anchors(), head.nk]))
}

/// Builds a Pose26 forward graph returning `(boxes, scores, kpts)`.
pub fn program_pose(cfg: &PoseConfig) -> Graph {
    let m = Model::new(cfg.base.dims());
    let (backbone, neck) = decl_features(&m, &cfg.base);
    let head = decl_pose_head(&m, cfg);
    let entry: [Tensor; 1 + ID_PORTS] = m.entry(
        EntryKind::Forward,
        entry_ports(&cfg.base).try_into().expect("twelve ports"),
    );
    let ids = &entry[..ID_PORTS];
    let img = &entry[ID_PORTS];
    let feats = run_features(&m, &cfg.base, &backbone, &neck, img, ids);
    let (boxes, scores) = run_head(&cfg.base, &head.detect, &feats, ids);
    let kpts = run_kpt_towers(&cfg.base, &head, &feats, ids);
    m.finish([
        (Role::Logits, &boxes),
        (Role::Visual, &scores),
        (Role::Taps, &kpts),
    ])
}

fn decl_yoloe_head(m: &Model, cfg: &YoloeConfig) -> YoloeHead {
    let ch = cfg.base.head_ch();
    let c3 = cfg.c3;
    let root = At::root(m).sub(&["model", "23"]);
    let p3 = if cfg.base.end2end {
        "one2one_cv3"
    } else {
        "cv3"
    };
    let cv2 = decl_cv2(&root, &cfg.base);
    let cv3 = std::array::from_fn(|i| {
        let at = root.sub(&[p3, &i.to_string()]);
        YoloeClsTower {
            d0: at.sub(&["0", "0"]).dwconv(ch[i], true),
            p0: at.sub(&["0", "1"]).conv(1, ch[i], c3, true),
            d1: at.sub(&["1", "0"]).dwconv(c3, true),
            p1: at.sub(&["1", "1"]).conv(1, c3, c3, true),
        }
    });
    YoloeHead { cv2, cv3 }
}

/// Builds a YOLOE-26 forward graph taking dynamic `(w_cls, b_cls)` heads.
pub fn program_yoloe(cfg: &YoloeConfig) -> Graph {
    let mut dims = cfg.base.dims();
    dims.push(Dim::bounded(CLASSES, cfg.max_classes));
    let m = Model::new(dims);
    let (backbone, neck) = decl_features(&m, &cfg.base);
    let head = decl_yoloe_head(&m, cfg);
    let mut ports = entry_ports(&cfg.base);
    for _ in 0..3 {
        ports.push(tessera_models_core::shared::port(
            Role::Visual,
            vec![CLASSES.into(), cfg.c3.into()],
            DType::F32,
        ));
        ports.push(tessera_models_core::shared::port(
            Role::Visual,
            vec![CLASSES.into()],
            DType::F32,
        ));
    }
    let entry: [Tensor; 1 + ID_PORTS + 6] = m.entry(
        EntryKind::Forward,
        ports.try_into().expect("eighteen ports"),
    );
    let ids = &entry[..ID_PORTS];
    let img = &entry[ID_PORTS];
    let feats = run_features(&m, &cfg.base, &backbone, &neck, img, ids);
    let boxes = run_box_towers(&cfg.base, &head.cv2, &feats, ids);
    let head_ids = [&ids[6], &ids[7], &ids[8]];
    let mut scores = Vec::with_capacity(3);
    for i in 0..3 {
        let ct = &head.cv3[i];
        let c = ct.p0.apply_1x1(&ct.d0.apply(&feats[i], head_ids[i]));
        let c = ct.p1.apply_1x1(&ct.d1.apply(&c, head_ids[i]));
        let w_cls = &entry[1 + ID_PORTS + 2 * i];
        let b_cls = &entry[1 + ID_PORTS + 2 * i + 1];
        let s = c.matmul_rows(w_cls).add(b_cls).act(Act::Sigmoid);
        scores.push(s.permute(&[0, 2, 1]));
    }
    let all_scores = scores[0]
        .concat(&scores[1])
        .concat(&scores[2])
        .permute(&[0, 2, 1]);
    m.finish([(Role::Logits, &boxes), (Role::Visual, &all_scores)])
}
