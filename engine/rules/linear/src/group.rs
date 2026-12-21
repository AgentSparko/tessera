//! Dense projections with direct weights and a shared input.

use tessera_device::{MatmulSite, match_matmul};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Read, Shape, Step, T, Tree};

/// Writes of a projection group, starting at the covering node.
pub struct Projections {
    slots: [(T, T); 4],
    widths: [usize; 4],
    count: usize,
}

impl Projections {
    /// Group matching projections without delaying any consumer.
    pub fn from_site(base: &MatmulSite, tree: &Tree, at: T, tile: Option<usize>) -> Self {
        let mut group = Projections {
            slots: [(at, base.w_t); 4],
            widths: [base.n, 0, 0, 0],
            count: 1,
        };
        let Some(tile) = tile.filter(|&w| w > 0 && base.n.is_multiple_of(w)) else {
            return group;
        };
        let scale = tree.input_scale(base.w_t);
        for &t in tree.users(base.x_t).iter().rev() {
            if t.0 >= at.0
                || tree.outputs.iter().any(|(o, _)| *o == t)
                || tree.users(t).first().is_some_and(|u| u.0 <= at.0)
                || group.slots[group.count - 1].0 == t
            {
                continue;
            }
            let Some(site) = match_matmul(tree, t, base.form.name(), 1) else {
                continue;
            };
            if site.x_t != base.x_t
                || site.k != base.k
                || site.n == 0
                || !site.n.is_multiple_of(tile)
                || site.y_bf16 != base.y_bf16
                || tree.node(t).form.name() != tree.node(at).form.name()
                || tree.compute_at(t) != tree.compute_at(at)
                || tree.input_scale(site.w_t) != scale
            {
                continue;
            }
            group.slots[group.count] = (t, site.w_t);
            group.widths[group.count] = site.n;
            group.count += 1;
            if group.count == group.slots.len() {
                break;
            }
        }
        group
    }
}

impl Projections {
    /// Widths enter both the launch and load key.
    pub fn widths(&self) -> [usize; 4] {
        self.widths
    }

    /// Check 32-bit dimensions and addressable tensor sizes.
    pub fn checked_width(&self, m: usize, k: usize) -> Option<usize> {
        let n = self
            .widths
            .into_iter()
            .try_fold(0usize, usize::checked_add)?;
        if [m, n, self.widths[0], k]
            .iter()
            .any(|&v| v == 0 || v > u32::MAX as usize)
        {
            return None;
        }
        n.checked_mul(k)?.checked_add(self.count * 4)?;
        m.checked_mul(k.max(n))?.checked_mul(4)?;
        Some(n)
    }

    /// Each direct matrix has its own format header.
    pub fn weight_bytes(&self, form: &dyn Stored, k: usize) -> usize {
        self.widths[..self.count]
            .iter()
            .map(|&n| form.bytes(n * k))
            .sum()
    }

    /// Read a single input and one matrix per output.
    pub fn draft(&self, kernel: impl Kernel + 'static, x: Read, m: usize) -> Draft {
        let reads =
            std::iter::once(x).chain(self.slots[..self.count].iter().map(|s| Read::Node(s.1)));
        let mut d = Draft::new(kernel, reads, m * self.widths[0]);
        for i in 1..self.count {
            d = d.also(self.slots[i].0, m * self.widths[i]);
        }
        d
    }

    /// Unused argument slots alias the first pair.
    pub fn launch(
        step: &Step,
        [m, k]: [usize; 2],
        widths: [usize; 4],
        flags: u32,
        multi: bool,
        grid: Shape,
    ) -> Launch {
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(m),
            Arg::count(widths[0]),
            Arg::count(k),
            Arg::value(&flags),
        ];
        if multi {
            for (i, &n) in widths.iter().enumerate().skip(1) {
                let j = if n > 0 { i } else { 0 };
                args.extend([step.read(1 + j), step.out_at(j), Arg::count(n)]);
            }
        }
        Launch { args, shape: grid }
    }
}
