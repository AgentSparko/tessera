//! Intel Xe2 MXFP8 GEMV over one picked matrix per row.

//! The grid's second axis carries the pair, and its pointers.

use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Matmul;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

use crate::gemv::{GemvForm, Sched, SchedChoice, V2_SOURCE, scaled_choice, scaled_dims};

pub(crate) const COMMON: &str = include_str!("common.kernel");
pub(crate) const DOTS_END: &str = concat!(include_str!("gemv_dots.kernel"), "#endif\n");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;

/// Output rows one launch covers, one grid axis deep.
const MAX_PAIRS: usize = 256;

tessera_kernel_registry::knob_table! {
    kernel "intel_picked_mxfp8" as PickedMxfp8Tune;
    // The generic picked kernel keeps every plan while off.
    on = 0, knob 0..=1;
    // The GEMV walk wins on the `0xe223` chip entry.
    on = 1, chip "0xe223";
}

/// The knob at the plan target, so `--shape` wins.
fn picked_on(tree: &Tree, rows: usize) -> bool {
    PickedMxfp8Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows)).on() == 1
}

/// One picked MXFP8 site and its chosen schedule.
#[derive(Clone, Copy, Debug)]
struct Site {
    x: T,
    w: T,
    ids: T,
    pairs: usize,
    n: usize,
    k: usize,
    pick: tessera_lower::sites::Picked,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
    choice: SchedChoice,
}

/// The site when `at` is a bare picked matmul.
fn site_at(tree: &Tree, at: T) -> Option<Site> {
    // A stage reading the product keeps its own kernel.
    let site: Matmul = tree.site(at)?;
    // A fused site keeps the product inside a `Term::Stage`.
    let pick = site.picked?;
    if !picked_on(tree, site.m) {
        return None;
    }
    if site.form.name() != "mxfp8" || !site.k.is_multiple_of(128) {
        return None;
    }
    if site.m == 0 || site.m > MAX_PAIRS {
        return None;
    }
    let x_bf16 = match tree.node(site.x).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let y_bf16 = match tree.node(at).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let tune = crate::gemv::Tune::of(&tree.knobs);
    let choice = scaled_choice(&tune, GemvForm::Mxfp8, site.n, site.k);
    // The V2 bodies read blocks as hoisted register dots.
    if !choice.reg || !matches!(choice.sched, Sched::SplitK | Sched::Coop | Sched::WideM) {
        return None;
    }
    Some(Site {
        x: site.x,
        w: site.w,
        ids: pick.ids,
        pairs: site.m,
        n: site.n,
        k: site.k,
        pick,
        x_bf16,
        y_bf16,
        form: site.form,
        choice,
    })
}

/// The compiled text and entry name of one picked schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Variant {
    pub(crate) kind: GemvForm,
    pub(crate) choice: SchedChoice,
    pub(crate) sg: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
}

/// One compiled picked variant, keyed for the source cache.
type VariantKey = (u8, u8, u8, u8, u8, u8, bool, bool);

impl Variant {
    fn key(self) -> VariantKey {
        let c = self.choice;
        (
            self.kind as u8,
            c.sched as u8,
            c.split as u8,
            c.chunk as u8,
            u8::from(c.reg),
            self.sg as u8,
            self.x_bf16,
            self.y_bf16,
        )
    }

    /// The entry name: picked prefix, io forms, schedule.
    pub(crate) fn entry(self) -> &'static str {
        static CACHE: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<VariantKey, &'static str>>,
        > = std::sync::OnceLock::new();
        let map = CACHE.get_or_init(Default::default);
        let key = self.key();
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(key).or_insert_with(|| {
            let act = match (self.x_bf16, self.y_bf16) {
                (false, false) => "",
                (true, false) => "_x",
                (false, true) => "_y",
                (true, true) => "_a",
            };
            let tag = match self.choice.sched {
                Sched::SplitK => format!("sk{}", self.choice.split),
                Sched::Coop => "coop".to_string(),
                Sched::WideM => "m".to_string(),
                Sched::WideR2 => "r".to_string(),
            };
            Box::leak(format!("intel_picked_mxfp8{act}_{tag}").into_boxed_str())
        })
    }

    /// The compiled kernel: the dense V2 walk, picked prologue.
    fn source(self) -> Source {
        static CACHE: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<VariantKey, &'static str>>,
        > = std::sync::OnceLock::new();
        let map = CACHE.get_or_init(Default::default);
        let key = self.key();
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        let text = *guard.entry(key).or_insert_with(|| {
            Box::leak(
                format!(
                    "{}{COMMON}{DOTS_END}{V2_SOURCE}",
                    self.defines(self.entry(), true)
                )
                .into_boxed_str(),
            )
        });
        Source::only(Backend::Intel, text, self.entry())
    }

    /// The schedule defines, with `PICKED` on request.
    pub(crate) fn defines(&self, entry: &str, picked: bool) -> String {
        let (sdef, split) = match self.choice.sched {
            Sched::SplitK => ("SCHED_SPLIT_K", Some(self.choice.split)),
            Sched::Coop => ("SCHED_COOP", None),
            Sched::WideM => ("SCHED_WIDE_M", None),
            Sched::WideR2 => ("SCHED_WIDE_M", None),
        };
        let mut prefix = format!(
            "#define FORM_MXFP8 1\n#define {sdef} 1\n#define SG_COUNT {}u\n\
             #define INTEL_GEMV_ENTRY {entry}\n#define MAX_M 1\n",
            self.sg
        );
        if let Some(split) = split {
            prefix.push_str(&format!("#define SPLIT_K {split}u\n"));
        }
        prefix.push_str("#define REG_DOT 1\n#define MXFP8_V2 1\n");
        prefix.push_str(&format!("#define SG_THREADS {}\n", self.sg * 16));
        if self.x_bf16 {
            prefix.push_str("#define X_BF16 1\n");
        }
        if self.y_bf16 {
            prefix.push_str("#define Y_BF16 1\n");
        }
        if picked {
            prefix.push_str("#define PICKED 1\n");
        }
        prefix
    }
}

/// The MXFP8 picked GEMV: one dense V2 walk per pair.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.variant().entry(),
    sizes = [self.pairs, self.n, self.k],
    work = self.pairs * self.n * self.k,
    guess = GUESS,
    accepts = picked_accepts,
    emits = picked_emits,
    needs = picked_needs(self),
    order = Order::PerConfig,
    source = self.variant().source(),
    launches = picked_launches,
    shape = Shape::grid((self.groups, self.pairs), self.threads),
    load = picked_load,
    load_key = load_key(((self.pairs, self.n, self.k, self.groups), (self.count, self.stride, self.offset, self.repeat, self.first), (self.kind as u8, self.choice.sched as u8, self.choice.split, self.sg, self.x_bf16, self.y_bf16))),
)]
struct IntelPickedMxfp8 {
    pairs: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
    x_bf16: bool,
    y_bf16: bool,
    kind: GemvForm,
    form: &'static dyn Stored,
    choice: SchedChoice,
    sg: usize,
    groups: usize,
    threads: usize,
    smem: usize,
}

impl IntelPickedMxfp8 {
    fn variant(&self) -> Variant {
        Variant {
            kind: self.kind,
            choice: self.choice,
            sg: self.sg,
            x_bf16: self.x_bf16,
            y_bf16: self.y_bf16,
        }
    }
}

fn picked_accepts(k: &IntelPickedMxfp8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn picked_emits(k: &IntelPickedMxfp8, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn picked_needs(k: &IntelPickedMxfp8) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: k.smem,
        group_threads: k.threads,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

/// One pair's walk, priced for the rank's own quarter.
fn picked_load(k: &IntelPickedMxfp8, _: usize) -> Option<Load> {
    let share = (k.pairs / 4).max(1) as f64;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let reads = vec![
        k.form.bytes(k.n * k.k) as f64 * share,
        (x_elem * k.k) as f64 * share,
    ];
    let div = match k.choice.sched {
        Sched::Coop => (k.threads / 16).max(1),
        Sched::SplitK => k.choice.split.max(1),
        _ => 1,
    };
    Some(Load {
        threads: k.groups * k.threads * k.pairs / 4,
        group: k.threads,
        trips: (k.k.div_ceil(512) as f64 / div as f64).max(1.0),
        reads,
        written: (y_elem * k.pairs * k.n) as f64,
        flight: 1024.0,
        group_bytes: k.smem as f64,
        trip: Ops {
            float: 8.0,
            int: 1.0,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

fn picked_launches(k: &IntelPickedMxfp8, step: &Step) -> Vec<Launch> {
    // The dense path repeats `x` in the two spare pointers.
    let mut args = crate::linear_args(step, 0, [k.pairs, k.n, k.k]);
    args.push(step.read(2));
    args.extend([
        Arg::count(k.count),
        Arg::count(k.stride),
        Arg::count(k.offset),
        Arg::count(k.repeat),
        Arg::count(k.first),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((k.groups, k.pairs), k.threads),
    }]
}

fn propose_picked_mxfp8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = site_at(tree, at)?;
    let Site {
        x,
        w,
        ids,
        pairs,
        n,
        k,
        pick,
        x_bf16,
        y_bf16,
        form,
        choice,
    } = site;
    let (sg, threads, groups, smem) = scaled_dims(GemvForm::Mxfp8, choice, n, 1);
    let kernel = IntelPickedMxfp8 {
        pairs,
        n,
        k,
        count: pick.count,
        stride: pick.stride,
        offset: pick.offset,
        repeat: pick.repeat,
        first: pick.first.unwrap_or(0),
        x_bf16,
        y_bf16,
        kind: GemvForm::Mxfp8,
        form,
        choice,
        sg,
        groups,
        threads,
        smem,
    };
    let reads = vec![Read::Node(x), Read::Node(w), Read::Node(ids)];
    Some(vec![Draft::new(kernel, reads, pairs * n)])
}

/// Why the site skips the GEMV, for the explain pass.
fn why_picked_mxfp8(tree: &Tree, at: T) -> Option<String> {
    let site: Matmul = tree.site(at)?;
    site.picked?;
    let mut why = Vec::new();
    if !picked_on(tree, site.m) {
        why.push("intel_picked_mxfp8:on=0".to_string());
    }
    if site.form.name() != "mxfp8" {
        why.push(format!("weight form {}", site.form.name()));
    }
    if !site.k.is_multiple_of(128) {
        why.push(format!("k={} is not a multiple of 128", site.k));
    }
    if site.m == 0 || site.m > MAX_PAIRS {
        why.push(format!("{} pairs, at most {MAX_PAIRS}", site.m));
    }
    let tune = crate::gemv::Tune::of(&tree.knobs);
    let choice = scaled_choice(&tune, GemvForm::Mxfp8, site.n, site.k);
    if !choice.reg {
        why.push("the register-dot walk is switched off".to_string());
    }
    if !matches!(choice.sched, Sched::SplitK | Sched::Coop | Sched::WideM) {
        why.push(format!("{:?} has no single-row body", choice.sched));
    }
    (!why.is_empty()).then(|| why.join("; "))
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_picked_mxfp8",
    propose_picked_mxfp8,
    why = why_picked_mxfp8
);
