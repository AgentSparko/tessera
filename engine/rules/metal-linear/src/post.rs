//! Elementwise post-ops the dense Metal kernels fuse, as in `dense.metal`.

use tessera_graph::{Act, Stage};
use tessera_linear::Product;
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::MapStage;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Launch, Shape, Step, T, Term, Tree};

/// A post-op code and two scales for `ml_post`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Post {
    pub(crate) code: u32,
    pub(crate) s0: u32,
    pub(crate) s1: u32,
}

impl Post {
    pub(crate) const NONE: Self = Self {
        code: 0,
        s0: 1.0f32.to_bits(),
        s1: 1.0f32.to_bits(),
    };
    pub(crate) const TANH_MUL: u32 = 4;
    pub(crate) const RELU2: u32 = 10;
    pub(crate) const CLAMPED_RELU2: u32 = 11;

    /// `ReLU^2` or `ReLU(cap * tanh(x / cap))^2` post-op.
    pub(crate) fn relu2(cap: f32) -> Self {
        if cap > 0.0 {
            Self {
                code: Self::CLAMPED_RELU2,
                s0: cap.recip().to_bits(),
                s1: cap.to_bits(),
            }
        } else {
            Self {
                code: Self::RELU2,
                s0: 1.0f32.to_bits(),
                s1: 1.0f32.to_bits(),
            }
        }
    }

    /// Matches the finishing stages. `allow_bin` admits bare add or mul.
    pub(crate) fn from_product(p: &Product, allow_bin: bool) -> Option<Self> {
        let f32_o = p.other_forms.len() == 1 && p.other_forms[0].name() == F32_FORM.name();
        use MapStage as S;
        let (code, s0, s1): (u32, f32, f32) = match (
            p.after.sum,
            p.other_forms.as_slice(),
            p.after.stages.as_slice(),
        ) {
            (0, [], []) => (0, 1.0, 1.0),
            (0, [], [S::Act(Act::Tanh)]) => (1, 1.0, 1.0),
            (0, [], [S::Act(Act::Sigmoid)]) => (2, 1.0, 1.0),
            (0, _, [S::Act(Act::Sigmoid), S::Mul]) if f32_o => (3, 1.0, 1.0),
            (0, _, [S::Act(Act::Tanh), S::Mul]) if f32_o => (4, 1.0, 1.0),
            (0, [], [S::Act(Act::Silu)]) => (5, 1.0, 1.0),
            (0, [], [S::Scale(s), S::Act(Act::Silu)]) => (5, *s, 1.0),
            (0, [], [S::Scale(a), S::Act(Act::Sigmoid), S::Scale(b)]) => (6, *a, *b),
            (0, _, [S::Act(Act::Silu), S::Mul]) if f32_o => (7, 1.0, 1.0),
            (0 | 1, _, [S::Add]) if allow_bin && f32_o => (8, 1.0, 1.0),
            (0 | 1, _, [S::Mul]) if allow_bin && f32_o => (9, 1.0, 1.0),
            (0, [], [S::Act(Act::Relu), S::Square]) => (Self::RELU2, 1.0, 1.0),
            (
                0,
                [],
                [
                    S::Scale(inv),
                    S::Act(Act::Tanh),
                    S::Scale(cap),
                    S::Act(Act::Relu),
                    S::Square,
                ],
            ) if *cap > 0.0 && cap.is_finite() && (*inv * *cap - 1.0).abs() <= 1e-5 => {
                (Self::CLAMPED_RELU2, *inv, *cap)
            }
            _ => return None,
        };
        Some(Self {
            code,
            s0: s0.to_bits(),
            s1: s1.to_bits(),
        })
    }

    pub(crate) fn has_other(self) -> bool {
        matches!(self.code, 3 | 4 | 7 | 8 | 9)
    }

    /// Binds inputs, `out`, `dims`, the code and both scales.
    pub(crate) fn launch(self, step: &Step, dims: &[usize], shape: Shape) -> Vec<Launch> {
        let (s0, s1) = (f32::from_bits(self.s0), f32::from_bits(self.s1));
        let other = if self.has_other() {
            step.read(2)
        } else {
            step.read(0)
        };
        let mut args = vec![step.read(0), step.read(1), other, step.out()];
        args.extend(dims.iter().map(|&d| Arg::count(d)));
        args.extend([Arg::value(&self.code), Arg::value(&s0), Arg::value(&s1)]);
        vec![Launch { args, shape }]
    }
}

/// Peels `ReLU^2` or `ReLU(cap * tanh(x / cap))^2` at `at`.
pub(crate) fn match_relu2(tree: &Tree, at: T) -> Option<(T, u32, f32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.args.len() != 2 || node.args[0] != node.args[1]
    {
        return None;
    }
    let relu = node.args[0];
    let rnode = tree.node(relu);
    if !tree.joins_square(relu)
        || rnode.term != Term::Stage(Stage::Act(Act::Relu))
        || rnode.form.name() != F32_FORM.name()
    {
        return None;
    }
    let &src = rnode.args.first()?;
    if let Some((inner, cap)) = Coded::softcap(tree, src) {
        let t = tree.node(src).args[0];
        let s = tree.node(t).args[0];
        if [src, t, s]
            .into_iter()
            .all(|n| tree.node(n).form.name() == F32_FORM.name())
            && !tree.root(inner)
        {
            return Some((inner, 2, cap));
        }
    }
    (!tree.root(src) && tree.node(src).form.name() == F32_FORM.name()).then_some((src, 1, 0.0))
}
