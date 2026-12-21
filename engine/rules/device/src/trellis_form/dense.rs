//! The dense trellis matmul that the device trellis rules lower.

use crate::form_bf16;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::sites::Rotated;
use tessera_lower::{Arg, Step, T, Term, Tree};
use tessera_mem::trellis::{Q7X_BOOK, parse_form, parse_form_cuda, parse_form_half};

#[derive(Clone, Copy)]
enum ParseMode {
    Whole,
    Half,
    Cuda,
}

/// `x` times a 2D trellis leaf `w`, maybe between rotations.
#[derive(Clone, Copy, Debug)]
pub struct Dense {
    pub x: T,
    pub w: T,
    /// `suh` and `svh`, when rotated.
    pub turn: Option<[T; 2]>,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub bits: u32,
    pub k2: u32,
    pub book: u32,
    pub x_bf16: bool,
    pub y_bf16: bool,
    pub form: &'static dyn Stored,
}

impl Dense {
    /// The trellis matmul at `at`, or why it cannot lower.
    pub fn find_with(
        tree: &Tree,
        at: T,
        block: usize,
        allow_bf16: bool,
    ) -> Option<Result<Self, String>> {
        Self::find_mode(tree, at, block, allow_bf16, ParseMode::Whole)
    }

    /// As `find_with`, also accepting half-width and `pmul1x-f16` forms.
    pub fn find_half(
        tree: &Tree,
        at: T,
        block: usize,
        allow_bf16: bool,
    ) -> Option<Result<Self, String>> {
        Self::find_mode(tree, at, block, allow_bf16, ParseMode::Half)
    }

    /// As `find_half`, also accepting CUDA `q7x` quad forms.
    pub fn find_cuda(
        tree: &Tree,
        at: T,
        block: usize,
        allow_bf16: bool,
    ) -> Option<Result<Self, String>> {
        Self::find_mode(tree, at, block, allow_bf16, ParseMode::Cuda)
    }

    fn find_mode(
        tree: &Tree,
        at: T,
        block: usize,
        allow_bf16: bool,
        mode: ParseMode,
    ) -> Option<Result<Self, String>> {
        let node = tree.node(at);
        let rotated = tree.site::<Rotated>(at);
        let (x, w, turn) = match rotated {
            Some(r) if r.block as usize == block => (r.x, r.w, Some([r.suh, r.svh])),
            _ if node.term == Term::Op(Op::Matmul) => (node.args[0], node.args[1], None),
            _ => return None,
        };
        if !tree.node(w).form.name().starts_with("trellis") {
            return None;
        }
        Some(Self::check(tree, at, [x, w], turn, block, allow_bf16, mode))
    }

    fn check(
        tree: &Tree,
        at: T,
        [x, w]: [T; 2],
        turn: Option<[T; 2]>,
        block: usize,
        allow_bf16: bool,
        mode: ParseMode,
    ) -> Result<Self, String> {
        let f32_form = |t: T| tree.node(t).form.name() == "f32";
        let y_name = tree.node(at).form.name();
        let y_bf16 = match y_name {
            "f32" => false,
            "bf16" if allow_bf16 => true,
            _ => return Err(format!("output form {y_name} (requires f32)")),
        };
        let form = tree.node(w).form;
        let parsed = match mode {
            ParseMode::Cuda => parse_form_cuda(form.name()).map(|(w, b)| {
                let whole = if b != Q7X_BOOK && w % 2 == 0 {
                    w / 2
                } else {
                    0
                };
                (whole, w, b)
            }),
            ParseMode::Half => parse_form_half(form.name())
                .map(|(k2, b)| (if k2 % 2 == 0 { k2 / 2 } else { 0 }, k2, b)),
            ParseMode::Whole => parse_form(form.name()).map(|(k, b)| (k, 2 * k, b)),
        };
        let Some((bits, k2, book)) = parsed else {
            return Err(format!("unsupported trellis form {}", form.name()));
        };
        let [n, k] = tree.node(w).shape[..] else {
            return Err("trellis weight is not 2D".into());
        };
        if !tree.leaf(w) {
            return Err("trellis weight is not a direct leaf".into());
        }
        for (name, size) in [("n", n), ("k", k)] {
            if !size.is_multiple_of(block) {
                return Err(format!(
                    "{name}={size} is not a multiple of {block} for trellis"
                ));
            }
        }
        let x_name = tree.node(x).form.name();
        let x_bf16 = match x_name {
            "f32" => false,
            "bf16" if allow_bf16 => true,
            _ => return Err(format!("input form {x_name} (requires f32)")),
        };
        let m = tree.elements(x) / k;
        if m == 0 {
            return Err("m=0".into());
        }
        if let Some([suh, svh]) = turn {
            if tree.elements(suh) != k || tree.elements(svh) != n {
                return Err("rotation scale length mismatch".into());
            }
            if !f32_form(suh) || !f32_form(svh) {
                return Err("rotation scales must be f32".into());
            }
        }
        Ok(Self {
            x,
            w,
            turn,
            m,
            n,
            k,
            bits,
            k2,
            book,
            x_bf16,
            y_bf16,
            form,
        })
    }

    pub fn turned(&self) -> bool {
        self.turn.is_some()
    }
}

/// Buffers, then `[m, n, k, splits]`, bits, book and turn.
pub fn launch_args(step: &Step, sizes: [usize; 4], bits: u32, book: u32, turned: bool) -> Vec<Arg> {
    let [m, n, k, splits] = sizes;
    let suh = if turned { step.read(2) } else { step.read(0) };
    let svh = if turned && splits == 1 {
        step.read(3)
    } else {
        step.read(0)
    };
    vec![
        step.read(0),
        step.read(1),
        suh,
        svh,
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(k),
        Arg::count(splits),
        Arg::value(&bits),
        Arg::value(&book),
        Arg::count(usize::from(turned)),
    ]
}

/// Matched 2D matmul site with leaf weight.
pub struct MatmulSite {
    pub x_t: T,
    pub w_t: T,
    pub form: &'static dyn Stored,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub x_bf16: bool,
    pub y_bf16: bool,
}

pub fn match_matmul(tree: &Tree, at: T, form_name: &str, k_mult: usize) -> Option<MatmulSite> {
    match_matmul_with(tree, at, |f| f.name() == form_name, k_mult)
}

pub fn match_matmul_with(
    tree: &Tree,
    at: T,
    weight: impl Fn(&dyn Stored) -> bool,
    k_mult: usize,
) -> Option<MatmulSite> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    if !weight(w_node.form) {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if k == 0 || !k.is_multiple_of(k_mult) {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x_t).form)?;
    let y_bf16 = form_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    Some(MatmulSite {
        x_t,
        w_t,
        form: w_node.form,
        m,
        n,
        k,
        x_bf16,
        y_bf16,
    })
}
