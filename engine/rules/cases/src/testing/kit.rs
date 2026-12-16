//! Plan, tensor, platform and knob helpers that rule tests share.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::{DType, DimExpr, DimName, Graph, Op};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Plan, Settings, Shape, Source, Step, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::{cosine_f32, max_abs_diff};

/// `dev` with each `kernel:knob=value` of `knobs`.
pub fn tuned(dev: &Device, knobs: &[impl AsRef<str>]) -> Device {
    let mut dev = dev.clone();
    for knob in knobs {
        dev.knobs.parse(knob.as_ref()).unwrap();
    }
    dev
}

/// The run settings of `backend`, when this build has them.
pub fn gpu_runs(backend: Backend) -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(backend))
}

/// The floats of an F32 or BF16 tensor.
pub fn to_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

/// Values of `t`, widened from BF16 if needed.
pub fn as_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::Bf16 {
        BF16_FORM.unpack_all(t.bytes())
    } else {
        t.floats().unwrap().to_vec()
    }
}

/// `(max_abs_diff, cosine)` between `got` and `want`.
pub fn diff_cos(got: &[f32], want: &[f32]) -> (f32, f32) {
    (max_abs_diff(got, want), cosine_f32(got, want))
}

/// Asserts finite `got` near `want` with cosine above `cos`.
pub fn close(got: &[f32], want: &[f32], lim: f32, cos: f32, tag: &str) {
    let (off, c) = diff_cos(got, want);
    let ok = got.len() == want.len() && got.iter().all(|x| x.is_finite());
    assert!(ok && off < lim && c > cos, "{tag}: {off:.3e}");
}

/// The bits of each float.
pub fn bits(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

/// First five inputs as `dt`, other floats as `out`.
pub fn retyped(mut g: Graph, dt: DType, out: DType) -> Graph {
    g.entries[0].inputs[..5]
        .iter_mut()
        .for_each(|p| p.ty.dtype = dt);
    for n in g.nodes.iter_mut().filter(|n| n.ty.dtype == DType::F32) {
        n.ty.dtype = [out, dt][usize::from(matches!(n.op, Op::Input { .. }))];
    }
    g
}

/// `g` with each `Rows` dim scaled by `n`.
pub fn rows_times(mut g: Graph, n: u64) -> Graph {
    let rows = DimExpr::from(DimName::Rows);
    let scaled = DimExpr::Mul(Box::new(rows.clone()), Box::new(n.into()));
    let types = g.entries[0].inputs.iter_mut().map(|p| &mut p.ty);
    for ty in types.chain(g.nodes.iter_mut().map(|n| &mut n.ty)) {
        for d in &mut ty.shape.0 {
            if *d == rows {
                *d = scaled.clone();
            }
        }
    }
    g
}

/// Some step of `plan` runs the kernel `name`.
pub fn has_step(plan: &Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == name)
}

/// Finds first step matching `rule` and optional kernel `name`.
pub fn rule_step<'a>(plan: &'a Plan, rule: &str, name: Option<&str>) -> &'a Step {
    plan.steps
        .iter()
        .find(|s| s.rule == rule && name.is_none_or(|n| s.kernel.name() == n))
        .unwrap_or_else(|| panic!("missing step rule={rule} name={name:?}"))
}

/// Runs `ins` on `r` and returns the first output.
pub fn run_step(r: &mut dyn tessera_run::Run, ins: &[Tensor]) -> Tensor {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.run(&views).unwrap().remove(0)
}

/// First `k` rows of each tensor in `x`.
pub fn head_rows(x: &[Tensor], k: usize) -> Vec<Tensor> {
    let mut out = Vec::new();
    for t in x {
        let mut sh = t.shape.clone();
        let stride = t.bytes().len() / sh[0];
        sh[0] = k;
        out.push(Tensor::from_bytes(sh, t.dtype(), &t.bytes()[..k * stride]));
    }
    out
}

/// Grid launch of `s` as (across, down, threads).
pub fn grid(s: &Step) -> (usize, usize, usize) {
    let Shape::Grid {
        across,
        down,
        threads,
    } = s.kernel.launches(s)[0].shape
    else {
        panic!("expected grid launch");
    };
    (across, down, threads)
}

/// A test GPU of `backend`: CUDA discrete, others integrated.
pub fn test_platform(backend: &'static str, arch: &str, group_bytes: usize) -> Platform {
    Platform::new(Asked {
        backend,
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes,
            ..Limits::assumed()
        },
        units: if backend == "cuda" { 188 } else { 40 },
        bandwidth: if backend == "cuda" { 1792e9 } else { 256e9 },
        integrated: backend != "cuda",
        memory: 64 << 30,
    })
}

/// Fixed backend source text of `src`.
pub fn fixed_src(src: Source, be: Backend) -> &'static str {
    match src {
        Source::Fixed { text, .. } => text[be],
        Source::Made(_) => "",
    }
}

/// Asserts every invalid knob spec in `specs` fails to parse.
pub fn assert_bad_knobs(base: &Device, specs: &[&str]) {
    let mut d = base.clone();
    for s in specs {
        assert!(d.knobs.parse(s).is_err(), "{s}");
    }
}

/// Target graph, sizes, device, and step selector for knob tests.
pub struct KnobTarget<'a> {
    pub g: &'a Graph,
    pub sizes: &'a [(DimName, u64)],
    pub base: &'a Device,
    pub be: Backend,
    pub rule: &'a str,
    pub name: Option<&'a str>,
}

impl<'a> KnobTarget<'a> {
    pub fn new(
        g: &'a Graph,
        sizes: &'a [(DimName, u64)],
        base: &'a Device,
        be: Backend,
        rule: &'a str,
        name: Option<&'a str>,
    ) -> Self {
        Self {
            g,
            sizes,
            base,
            be,
            rule,
            name,
        }
    }

    pub fn plan(&self, specs: &[&str]) -> Plan {
        lower(self.g, 0, self.sizes, &tuned(self.base, specs)).unwrap()
    }

    /// Checks `prefix` and `load_key` change iff `hit`.
    pub fn check_prefix(&self, specs: &[&str], prefix: &str, hit: bool) {
        let (p0, p1) = (self.plan(&[]), self.plan(specs));
        let [s0, s1] = [&p0, &p1].map(|p| rule_step(p, self.rule, self.name));
        let head: Vec<_> = prefix.split_whitespace().take(2).collect();
        assert!(!fixed_src(s0.kernel.source(), self.be).starts_with(&head.join(" ")));
        let got = fixed_src(s1.kernel.source(), self.be).starts_with(prefix);
        assert_eq!(got, hit, "{specs:?}");
        let moved = s0.kernel.load_key() != s1.kernel.load_key();
        assert_eq!(moved, hit, "{specs:?}");
    }

    /// Checks each `"{spec},{tail}"` against `prefix` and `load_key`.
    pub fn check_scoped(&self, spec: &str, prefix: &str, cases: &[(&str, bool)]) {
        for &(tail, hit) in cases {
            let full = format!("{spec},{tail}");
            self.check_prefix(&[&full], prefix, hit);
        }
    }
}
