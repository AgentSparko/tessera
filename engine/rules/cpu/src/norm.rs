//! Native SIMD CPU RMSNorm and fused add+RMSNorm rules.

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Term, Tree, ZoneKind, sites,
};

/// Native CPU entry signature for RMSNorm.
#[kernel]
fn cpu_rms_norm(
    x: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    out: BufMut<F32>,
    rows: u32,
    width: u32,
    strip: u32,
    eps: f32,
    flags: u32,
    #[build] w_form: &'static dyn Stored,
) {
    if gid() >= rows * width + strip + flags + (x[0] + w[0] + out[0] + eps) as u32 {
        return;
    }
}

/// Native CPU entry signature for fused add+RMSNorm.
#[kernel]
fn cpu_add_rms_norm(
    a: Buf<F32>,
    b: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    out: BufMut<F32>,
    sum_out: BufMut<F32>,
    rows: u32,
    width: u32,
    strip: u32,
    eps: f32,
    flags: u32,
    #[build] w_form: &'static dyn Stored,
) {
    if gid()
        >= rows * width + strip + flags + (a[0] + b[0] + w[0] + out[0] + sum_out[0] + eps) as u32
    {
        return;
    }
}

tessera_lower::knob_table! {
    kernel "cpu_rms_norm" as NormTune;
    par_elems = 131_072, knob 16_384..=4_194_304;
    groups = 0, knob 0..=256;
}

/// Adaptive row strip avoiding Rayon overhead on small launches.
fn row_strip(rows: usize, width: usize, par_elems: usize, groups: usize) -> usize {
    if rows * width < par_elems {
        rows.max(1)
    } else {
        let g = if groups == 0 {
            crate::host_threads() * 2
        } else {
            groups
        };
        rows.div_ceil(g.max(1)).clamp(1, 64)
    }
}

/// Encodes supported norm weight dtype into `flags` bits `3..5`.
fn weight_code(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

fn accepts_norm(input: usize, form: &dyn Stored, w_idx: usize, w_form: &dyn Stored) -> bool {
    if input == w_idx {
        form.name() == w_form.name()
    } else {
        form.name() == "f32"
    }
}

#[derive(Clone, Copy, Debug)]
struct NormCfg {
    rows: usize,
    width: usize,
    strip: usize,
    eps: f32,
    weighted: bool,
    w_form: &'static dyn Stored,
}

impl NormCfg {
    fn from_site(
        tree: &Tree,
        site: &sites::Stage,
        eps: f32,
        weighted: bool,
        w_form: &'static dyn Stored,
    ) -> Self {
        let rows = site.len / site.width;
        let target = tessera_lower::module::Target {
            rows: rows as u64,
            chip: &tree.chip,
        };
        let tune = NormTune::at(&tree.knobs, target);
        Self {
            rows,
            width: site.width,
            strip: row_strip(rows, site.width, tune.par_elems(), tune.groups()),
            eps,
            weighted,
            w_form,
        }
    }

    fn weight_flags(self) -> usize {
        let code = if self.weighted {
            weight_code(self.w_form).unwrap_or(0)
        } else {
            0
        };
        usize::from(self.weighted) | (code << 3)
    }

    fn launch(self, flags: usize, bufs: &[Arg]) -> Vec<Launch> {
        let strip = self.strip.max(1);
        let shape = Shape::Grid {
            across: self.rows.div_ceil(strip),
            down: 1,
            threads: 1,
        };
        let mut args = bufs.to_vec();
        args.extend([
            Arg::count(self.rows),
            Arg::count(self.width),
            Arg::count(strip),
            Arg::value(&self.eps),
            Arg::count(flags),
        ]);
        vec![Launch { args, shape }]
    }
}

/// Rows scaled by their root mean square and optional gains.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_rms_norm",
    sizes = [self.0.rows, self.0.width],
    work = self.0.rows * self.0.width,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = accepts_norm(input, form, 1, self.0.w_form),
    source = Source::named(cpu_rms_norm_ir(self.0.w_form), "cpu_rms_norm"),
    launches = norm_launches,
)]
struct RmsNorm(NormCfg);

fn norm_launches(k: &RmsNorm, step: &Step) -> Vec<Launch> {
    let w = if k.0.weighted {
        step.read(1)
    } else {
        step.read(0)
    };
    k.0.launch(k.0.weight_flags(), &[step.read(0), w, step.out()])
}

/// Fused elementwise add and RMSNorm with optional saved sum.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_add_rms_norm",
    sizes = [self.cfg.rows, self.cfg.width],
    work = self.cfg.rows * self.cfg.width * 2,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = accepts_norm(input, form, 2, self.cfg.w_form),
    source = Source::named(cpu_add_rms_norm_ir(self.cfg.w_form), "cpu_add_rms_norm"),
    launches = add_norm_launches,
)]
struct AddRmsNorm {
    cfg: NormCfg,
    save_sum: bool,
}

fn add_norm_launches(k: &AddRmsNorm, step: &Step) -> Vec<Launch> {
    let w = if k.cfg.weighted {
        step.read(2)
    } else {
        step.read(0)
    };
    let sum_out = if k.save_sum {
        step.out_at(1)
    } else {
        step.out()
    };
    let flags = k.cfg.weight_flags() | (usize::from(k.save_sum) << 2);
    k.cfg
        .launch(flags, &[step.read(0), step.read(1), w, step.out(), sum_out])
}

fn propose_rms(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let mut reads = vec![site.x];
    let w_form: &'static dyn Stored = if let Some((w, _)) = site.operand {
        let form = tree.node(w).form;
        weight_code(form)?;
        reads.push(w);
        form
    } else {
        F32_FORM
    };
    let kernel = RmsNorm(NormCfg::from_site(tree, &site, eps, weighted, w_form));
    Some(vec![Draft::new(kernel, reads, site.len)])
}

fn propose_add_rms(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let sum = site.x;
    let sum_node = tree.node(sum);
    if sum_node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = sum_node.args.as_slice() else {
        return None;
    };
    let (a, b) = (*a, *b);
    if tree.elements(a) != site.len || tree.elements(b) != site.len {
        return None;
    }
    if tree.node(a).form.name() != "f32" || tree.node(b).form.name() != "f32" {
        return None;
    }
    let save_sum = tree.root(sum);
    if save_sum && sum_node.form.name() != "f32" {
        return None;
    }
    let mut reads = vec![a, b];
    let w_form: &'static dyn Stored = if let Some((w, _)) = site.operand {
        let form = tree.node(w).form;
        weight_code(form)?;
        reads.push(w);
        form
    } else {
        F32_FORM
    };
    let kernel = AddRmsNorm {
        cfg: NormCfg::from_site(tree, &site, eps, weighted, w_form),
        save_sum,
    };
    let mut draft = Draft::new(kernel, reads, site.len);
    if save_sum {
        draft = draft.also(sum, site.len);
    }
    Some(vec![draft])
}

tessera_lower::rule!("cpu_rms_norm", propose_rms);
tessera_lower::rule!("cpu_add_rms_norm", propose_add_rms);
