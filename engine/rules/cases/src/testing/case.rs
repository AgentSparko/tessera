//! The JSON form of one lowering case.

use serde::Deserialize;
use std::collections::BTreeMap;
use tessera_graph::DimName;
use tessera_lower::form::{Load, kept_writable, named};
use tessera_lower::{Backend, Compute, Device, Limits, Pins, Platform, kept, rules};
use tessera_run_device::testing::host;
use tessera_testkit::Placed;
use tessera_testkit::graphs::{
    AbsorbedQ, Attend, AttnRes, ConvRows, ConvWhole, DeltaRule, Dense, DflashConv, Gate, GateBlend,
    GateDown, GdnAb, HcMix, HcPost, Hyper, Lightning, Listed, Matmul, MlaKv, Multi, Narrow, Near,
    NormGate, PartialQ, PickedRows, PickedTrellis, PostGateNorm, QsaAttend, QsaIndex, RmsMix,
    Route, Routed, SharedMlp, SplitMla, SsmScan, Stacked, Swiglu, TrellisPick, TurnedLinear,
    WideTopK, absorbed_q, attend, attn_res, conv_rows, conv_whole, delta_rule, dense_spec,
    dflash_conv, gate_blend, gate_down, gdn_ab, hc_mix, hc_post, hyper, lightning, listed, matmul,
    mla_kv, multi, narrow, near, norm_gate, partial_q, picked_rows, picked_trellis_spec,
    post_gate_norm, qsa_attend, qsa_index, resid_gate, rms_mix, route, routed_spec, shared_mlp,
    split_mla, ssm_scan, stacked, swiglu, trellis_pick, turned_linear, wide_top_k,
};

/// One graph, its sizes, one device, one expected plan.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub name: String,
    pub graph: Graph,
    /// Dim name to size, for lowering and inputs.
    pub sizes: BTreeMap<String, u64>,
    pub platform: Target,
    pub pins: PinSet,
    pub compute: Compute,
    pub knobs: Vec<String>,
    /// Rule to choose where it fits. Its wins never count.
    #[serde(default)]
    pub favor: Option<String>,
    /// Kernel names never to choose.
    #[serde(default)]
    pub bar: Vec<String>,
    /// A host case also runs on each live GPU.
    #[serde(default)]
    pub live: bool,
    /// Where kept rows lie, a `kept` layout name.
    pub layout: String,
    /// Calls in order over shared kept rows. None runs once.
    pub calls: Vec<Call>,
    pub gain: Gain,
    /// Noise offset and gain by weight path or `input:<port>`.
    pub spread: Vec<(String, f32, f32)>,
    pub want: Want,
    /// Parity bound. Required when the want picks a step.
    pub tol: Option<Tol>,
    /// Why this case stays beside a case with its signature.
    pub reason: Option<String>,
    /// The file the case came from.
    #[serde(skip)]
    pub file: String,
}

/// The scale of input noise and of weight noise.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gain {
    pub inputs: f32,
    pub weights: f32,
}

/// The larger of `abs` and `peak` times the reference peak.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tol {
    pub abs: f32,
    pub peak: f32,
}

/// One call: a slot and a position for each row.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    pub slots: Vec<u32>,
    pub positions: Vec<u32>,
    /// Sizes that replace the case's sizes for this call.
    #[serde(default)]
    pub sizes: BTreeMap<String, u64>,
}

/// One call's sizes and its stated rows, if any.
pub struct CallSizes<'a> {
    pub sizes: Vec<(DimName, u64)>,
    pub placed: Option<Placed<'a>>,
}

/// A graph builder from `tessera_testkit::graphs` and its spec.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Graph {
    Gate(Gate),
    Multi(Multi),
    Swiglu(Swiglu),
    GdnAb(GdnAb),
    PickedRows(PickedRows),
    Near(Near),
    Hyper(Hyper),
    RmsMix(RmsMix),
    Route(Route),
    WideTopK(WideTopK),
    GateDown(GateDown),
    GateBlend(GateBlend),
    HcMix(HcMix),
    HcPost(HcPost),
    Narrow(Narrow),
    SharedMlp(SharedMlp),
    AttnRes(AttnRes),
    NormGate(NormGate),
    PostGateNorm(PostGateNorm),
    QsaIndex(QsaIndex),
    Listed(Listed),
    SplitMla(SplitMla),
    Matmul(Matmul),
    Routed(Routed),
    Attend(Attend),
    Lightning(Lightning),
    MlaKv(MlaKv),
    AbsorbedQ(AbsorbedQ),
    PartialQ(PartialQ),
    QsaAttend(QsaAttend),
    ConvRows(ConvRows),
    ConvWhole(ConvWhole),
    DflashConv(DflashConv),
    DeltaRule(DeltaRule),
    SsmScan(SsmScan),
    TurnedLinear(TurnedLinear),
    TrellisPick(TrellisPick),
    PickedTrellis(PickedTrellis),
    Dense(Dense),
    Stacked(Stacked),
}

/// The device the pick check lowers for.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Target {
    /// The host this test runs on.
    Host,
    Mock(Box<Mock>),
}

/// A GPU platform the pick check imitates.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mock {
    pub backend: String,
    pub arch: String,
    /// The hardware name. It picks a known chip cost model.
    pub name: String,
    pub units: usize,
    /// Bytes a second.
    pub bandwidth: f64,
    /// Replaces the base `lanes`.
    pub lanes: Option<usize>,
    /// Replaces the base `group_threads`.
    pub group_threads: Option<usize>,
    /// Replaces the base `group_bytes`.
    pub group_bytes: Option<usize>,
    /// The fp16 matrix tile, if the device has one.
    #[serde(default)]
    pub fp16_tile: Option<[usize; 3]>,
    /// The bf16 matrix tile, if the device has one.
    #[serde(default)]
    pub bf16_tile: Option<[usize; 3]>,
    /// The block-scaled mxfp8 tile, if the device has one.
    #[serde(default)]
    pub mxfp8_tile: Option<[usize; 3]>,
    /// Whether the Metal compiler supports MSL 3.1 bfloat tiles.
    #[serde(default)]
    pub msl_bfloat: bool,
    /// Whether MSL 4.0 tensor ops run on matrix units.
    #[serde(default)]
    pub tensor_ops: bool,
}

/// Forms of weights, activations, kept rows and outputs, by name.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinSet {
    pub weights: String,
    /// A null keeps the device default.
    #[serde(deserialize_with = "Option::deserialize")]
    pub activations: Option<String>,
    pub outputs: String,
    /// The form of kept rows.
    pub kept: String,
    /// Weight path patterns and their forms. The last match wins.
    pub named: Vec<(String, String)>,
}

/// The steps a plan must have, or a failure.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Want {
    /// A step with this kernel and fixed entry.
    Pick { kernel: String, entry: String },
    /// A step with this kernel name, of any source.
    Kernel(String),
    /// No kernel name or entry starts with this prefix.
    Decline(String),
    /// Lowering fails.
    Fails,
    /// Every one of these wants.
    All(Vec<Want>),
}

/// `spec` as text, with `fields` zeroed unless `sized`.
macro_rules! sizeless {
    ($spec:expr, $sized:expr, $($field:ident),+ $(; $($opt:ident),+)?) => {{
        let mut spec = $spec.clone();
        if !$sized {
            $(spec.$field = 0;)+
            $($(spec.$opt = spec.$opt.map(|_| 0);)+)?
        }
        format!("{spec:?}")
    }};
}

impl Graph {
    pub fn build(&self) -> tessera_graph::Graph {
        match self {
            Graph::Gate(spec) => resid_gate(spec),
            Graph::Multi(spec) => multi(spec),
            Graph::Swiglu(spec) => swiglu(spec),
            Graph::GdnAb(spec) => gdn_ab(spec),
            Graph::PickedRows(spec) => picked_rows(spec),
            Graph::Near(spec) => near(spec),
            Graph::Hyper(spec) => hyper(spec),
            Graph::RmsMix(spec) => rms_mix(spec),
            Graph::Route(spec) => route(spec),
            Graph::WideTopK(spec) => wide_top_k(spec),
            Graph::GateDown(spec) => gate_down(spec),
            Graph::GateBlend(spec) => gate_blend(spec),
            Graph::HcMix(spec) => hc_mix(spec),
            Graph::HcPost(spec) => hc_post(spec),
            Graph::Narrow(spec) => narrow(spec),
            Graph::SharedMlp(spec) => shared_mlp(spec),
            Graph::AttnRes(spec) => attn_res(spec),
            Graph::NormGate(spec) => norm_gate(spec),
            Graph::PostGateNorm(spec) => post_gate_norm(spec),
            Graph::QsaIndex(spec) => qsa_index(spec),
            Graph::Listed(spec) => listed(spec),
            Graph::SplitMla(spec) => split_mla(spec),
            Graph::Matmul(spec) => matmul(spec),
            Graph::Routed(spec) => routed_spec(spec),
            Graph::Attend(spec) => attend(spec),
            Graph::Lightning(spec) => lightning(spec),
            Graph::MlaKv(spec) => mla_kv(spec),
            Graph::AbsorbedQ(spec) => absorbed_q(spec),
            Graph::PartialQ(spec) => partial_q(spec),
            Graph::QsaAttend(spec) => qsa_attend(spec),
            Graph::ConvRows(spec) => conv_rows(spec),
            Graph::ConvWhole(spec) => conv_whole(spec),
            Graph::DflashConv(spec) => dflash_conv(spec),
            Graph::DeltaRule(spec) => delta_rule(spec),
            Graph::SsmScan(spec) => ssm_scan(spec),
            Graph::TurnedLinear(spec) => turned_linear(spec),
            Graph::TrellisPick(spec) => trellis_pick(spec),
            Graph::PickedTrellis(spec) => picked_trellis_spec(spec),
            Graph::Dense(spec) => dense_spec(spec),
            Graph::Stacked(spec) => stacked(spec),
        }
    }

    /// The spec as text. `sized` keeps the widths and bounds.
    pub fn shape(&self, sized: bool) -> String {
        match self {
            Graph::Gate(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.width, spec.max_rows) = (0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Multi(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.max_rows) = (0, 0);
                    spec.outputs.iter_mut().for_each(|p| p.n = 0);
                }
                format!("{spec:?}")
            }
            Graph::Swiglu(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.n, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::GdnAb(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.n, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::PickedRows(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.n, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Near(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.pixels, spec.width, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Hyper(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.rows, spec.hidden) = (0, 0);
                }
                format!("{spec:?}")
            }
            Graph::RmsMix(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.width, spec.max_rows) = (0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Route(spec) => sizeless!(spec, sized, width, top_k, max_rows),
            Graph::WideTopK(spec) => sizeless!(spec, sized, max_rows, max_width, top_k),
            Graph::GateDown(spec) => sizeless!(spec, sized, rank, max_rows),
            Graph::GateBlend(spec) => sizeless!(spec, sized, width, rank, max_rows),
            Graph::HcMix(spec) => sizeless!(spec, sized, hidden, rank, inject, max_rows),
            Graph::HcPost(spec) => sizeless!(spec, sized, hc, hidden, max_rows),
            Graph::Narrow(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::SharedMlp(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::AttnRes(spec) => sizeless!(spec, sized, prev, width, max_rows),
            Graph::NormGate(spec) => sizeless!(spec, sized, heads, width, max_rows),
            Graph::PostGateNorm(spec) => sizeless!(spec, sized, heads, head_dim, groups, max_rows),
            Graph::QsaIndex(spec) => sizeless!(spec, sized, seqs, context),
            Graph::Listed(spec) => sizeless!(spec, sized, seqs, context),
            Graph::SplitMla(spec) => sizeless!(spec, sized, seqs, context, max_rows),
            Graph::Matmul(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::Routed(spec) => sizeless!(spec, sized, max_seqs, max_rows, width, out),
            Graph::Attend(spec) => sizeless!(spec, sized, seqs, max_rows, context),
            Graph::Lightning(spec) => sizeless!(spec, sized, seqs, context; max_rows),
            Graph::MlaKv(spec) => sizeless!(spec, sized, seqs, max_rows, context),
            Graph::AbsorbedQ(spec) => sizeless!(spec, sized, max_rows),
            Graph::PartialQ(spec) => sizeless!(spec, sized, seqs, context),
            Graph::QsaAttend(spec) => sizeless!(spec, sized, seqs, context; max_rows),
            Graph::ConvRows(spec) => sizeless!(spec, sized, max_rows),
            Graph::ConvWhole(spec) => sizeless!(spec, sized, seqs, context),
            Graph::DflashConv(spec) => sizeless!(spec, sized, max_picks; max_rows),
            Graph::DeltaRule(spec) => sizeless!(spec, sized, seqs, context; max_rows),
            Graph::SsmScan(spec) => sizeless!(spec, sized, seqs, context; max_rows),
            Graph::TurnedLinear(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::TrellisPick(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::PickedTrellis(spec) => sizeless!(spec, sized, k, n),
            Graph::Dense(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::Stacked(spec) => sizeless!(spec, sized, block_rows, width, max_rows),
        }
    }
}

/// The registered form called `name`.
pub fn form(name: &str) -> Result<&'static dyn Load, String> {
    named(name).ok_or_else(|| format!("no form named {name}"))
}

impl PinSet {
    pub fn pins(&self) -> Result<Pins, String> {
        let mut pins = Pins::all(form(&self.weights)?).outputs(form(&self.outputs)?);
        if let Some(act) = &self.activations {
            pins = pins.activations(form(act)?);
        }
        let kept = form(&self.kept)?;
        if !kept_writable(kept) {
            return Err(format!("kept form {} is not writable", self.kept));
        }
        pins = pins.kept(kept);
        for (path, name) in &self.named {
            pins = pins.pin(path, form(name)?);
        }
        Ok(pins)
    }
}

impl Want {
    /// Whether parity has a step to run.
    pub fn picks(&self) -> bool {
        match self {
            Want::Pick { .. } | Want::Kernel(_) => true,
            Want::Decline(_) | Want::Fails => false,
            Want::All(all) => all.iter().any(Want::picks),
        }
    }

    /// The want as one short line.
    pub fn short(&self) -> String {
        match self {
            Want::Pick { kernel, entry } => format!("{kernel}:{entry}"),
            Want::Kernel(kernel) => kernel.clone(),
            Want::Decline(prefix) => format!("not {prefix}*"),
            Want::Fails => "fails".into(),
            Want::All(all) => {
                let parts: Vec<String> = all.iter().map(Want::short).collect();
                parts.join(" + ")
            }
        }
    }
}

impl Tol {
    /// The bound for one reference output.
    pub fn bound(self, want: &[f32]) -> f32 {
        let mut peak = 0.0f32;
        for v in want {
            peak = peak.max(v.abs());
        }
        self.abs.max(self.peak * peak)
    }
}

impl Case {
    /// Offset and gain of `name`, else `gain`. Last match wins.
    pub fn spread_of(&self, name: &str, gain: f32) -> (f32, f32) {
        match self.spread.iter().rev().find(|(n, _, _)| n == name) {
            Some((_, offset, gain)) => (*offset, *gain),
            None => (0.0, gain),
        }
    }

    /// Whether a live device of `arch` is this case's chip.
    pub fn own_chip(&self, arch: &str) -> bool {
        match &self.platform {
            Target::Host => true,
            Target::Mock(m) => m.arch == arch && !m.limited(),
        }
    }

    /// The backend name parity runs on.
    pub fn backend(&self) -> &str {
        match &self.platform {
            Target::Host => "host",
            Target::Mock(m) => &m.backend,
        }
    }

    /// The arch name the dominance report groups by.
    pub fn arch(&self) -> &str {
        match &self.platform {
            Target::Host => "host",
            Target::Mock(m) => &m.arch,
        }
    }

    /// Each size, keyed by its built-in dim name.
    pub fn dims(&self) -> Result<Vec<(DimName, u64)>, String> {
        let mut out = Vec::new();
        for (name, size) in &self.sizes {
            let dim = DimName::parse(name);
            if matches!(dim, DimName::Named(_)) {
                return Err(format!("no built-in dim named {name}"));
            }
            out.push((dim, *size));
        }
        Ok(out)
    }

    /// Each call's sizes and rows. `Rows` counts the call's rows.
    pub fn call_sizes(&self) -> Result<Vec<CallSizes<'_>>, String> {
        let dims = self.dims()?;
        if self.calls.is_empty() {
            return Ok(vec![CallSizes {
                sizes: dims,
                placed: None,
            }]);
        }
        if !dims.iter().any(|(d, _)| *d == DimName::Rows) {
            return Err("calls need a Rows size".into());
        }
        let mut out = Vec::new();
        for (i, call) in self.calls.iter().enumerate() {
            let n = call.slots.len();
            if n == 0 || n != call.positions.len() {
                return Err(format!(
                    "call {i}: {n} slots, {} positions",
                    call.positions.len()
                ));
            }
            let mut sizes = dims.clone();
            for (d, size) in &mut sizes {
                if *d == DimName::Rows {
                    *size = n as u64;
                }
            }
            for (name, size) in &call.sizes {
                let dim = DimName::parse(name);
                match sizes.iter_mut().find(|(d, _)| *d == dim) {
                    Some((_, at)) if dim != DimName::Rows => *at = *size,
                    _ => {
                        return Err(format!(
                            "call {i}: {name} must be a case size other than Rows"
                        ));
                    }
                }
            }
            let placed = Placed {
                slots: &call.slots,
                positions: &call.positions,
            };
            out.push(CallSizes {
                sizes,
                placed: Some(placed),
            });
        }
        Ok(out)
    }

    /// Adds pins, compute, knobs, favor and bars to `base`.
    pub fn tune(&self, base: Device) -> Result<Device, String> {
        let mut dev = self.unbarred(base)?;
        for kernel in &self.bar {
            dev = dev.without(kernel.as_str());
        }
        Ok(dev)
    }

    /// `tune` without the bars.
    fn unbarred(&self, base: Device) -> Result<Device, String> {
        let mut dev = base.pinned(self.pins.pins()?).with_compute(self.compute);
        dev.kept = kept::named(&self.layout).ok_or(format!("no layout {}", self.layout))?;
        for knob in &self.knobs {
            dev.knobs.parse(knob)?;
        }
        if let Some(rule) = &self.favor {
            if !rules().iter().any(|r| r.name == rule) {
                return Err(format!(
                    "favor names {rule}, which is not a registered rule"
                ));
            }
            dev = dev.favoring(rule.as_str());
        }
        Ok(dev)
    }

    /// The pick check's platform, before the case's settings.
    fn base(&self) -> Result<Device, String> {
        Ok(match &self.platform {
            Target::Host => Device::guess(&host()),
            Target::Mock(m) => Device::default().on(m.platform()?),
        })
    }

    /// The device the pick check lowers for.
    pub fn mock(&self) -> Result<Device, String> {
        self.tune(self.base()?)
    }

    /// The pick check's device without the bars.
    pub fn mock_unbarred(&self) -> Result<Device, String> {
        self.unbarred(self.base()?)
    }
}

impl Mock {
    /// Whether a limit differs from the shared base.
    pub fn limited(&self) -> bool {
        let base = Mock {
            lanes: None,
            group_threads: None,
            group_bytes: None,
            ..self.clone()
        };
        let of = |m: &Mock| {
            let l = m.limits();
            (l.lanes, l.group_threads, l.group_bytes)
        };
        of(self) != of(&base)
    }

    /// The shared base limits, then this case's limits.
    fn limits(&self) -> Limits {
        let mut limits = Limits::assumed();
        if self.backend == "metal" {
            limits.group_bytes = 32 * 1024;
            limits.dynamic_group_bytes = 0;
        } else {
            limits.group_bytes = 48 * 1024;
            limits.dynamic_group_bytes = 99 * 1024;
        }
        limits.msl_bfloat = self.msl_bfloat;
        limits.tensor_ops = self.tensor_ops;
        if let Some(lanes) = self.lanes {
            limits.lanes = lanes;
        }
        if let Some(threads) = self.group_threads {
            limits.group_threads = threads;
        }
        if let Some(bytes) = self.group_bytes {
            limits.group_bytes = bytes;
        }
        limits
    }

    /// The shared GPU base, then this case's fields.
    pub fn platform(&self) -> Result<Platform, String> {
        if Backend::named(&self.backend).is_none() {
            return Err(format!("no backend named {}", self.backend));
        }
        // `sm_121a` is a compile target. The platform is `sm_121`.
        if self.backend == "cuda" && self.arch.ends_with('a') {
            let arch = self.arch.trim_end_matches('a');
            return Err(format!("arch {}: write {arch}", self.arch));
        }
        let mut plat = Platform::assumed(self.limits());
        plat.backend.clone_from(&self.backend);
        plat.arch.clone_from(&self.arch);
        plat.name.clone_from(&self.name);
        plat.units = self.units;
        plat.bandwidth = self.bandwidth;
        plat.integrated = self.backend == "metal";
        if let Some(row) = plat.row.as_mut() {
            row.fp16_tile = self.fp16_tile.or(self.bf16_tile);
            row.bf16_tile = self.bf16_tile;
            row.mxfp8_tile = self.mxfp8_tile;
        }
        Ok(plat)
    }
}
