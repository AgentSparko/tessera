//! Fused TMA-swizzled prep chain paired with MXFP8 prefill matmul.

use super::{PrefillSite, epi_supported, mm_kernel, pick_site, split_red_draft};
use tessera_linear::match_mm_site;
use tessera_lower::{Draft, Read, T, Tree};

/// Fused TMA-swizzled prep chain paired with MXFP8 prefill matmul.
pub fn fused_prep_mm(
    tree: &Tree,
    at: T,
    make_prep: impl Fn(T, usize, usize) -> Option<Vec<Draft>>,
) -> Option<Vec<Draft>> {
    let mut out = Vec::new();
    let mut add = |big: bool, pick: fn(&Tree, T) -> Option<PrefillSite>| -> Option<()> {
        let Some((mut s, epi)) = match_mm_site(tree, at, pick) else {
            return Some(());
        };
        if !epi_supported(tree, at, s.mat, &epi) {
            return Some(());
        }
        let preps = make_prep(s.b.x, s.b.m, s.b.k)?;
        let (p, c) = (preps.len().checked_sub(1)?, usize::from(!out.is_empty()));
        s.inline_x = false;
        let eo = (s.ks == 1).then_some(&epi);
        let mut rd = vec![Read::Draft(p), Read::Node(s.b.w)];
        if s.ks == 1 {
            rd.extend(epi.other.into_iter().chain(epi.bias2).map(Read::Node));
        }
        let mm = Draft::new(mm_kernel(&s, big, s.ks, eo), rd, s.ks * s.b.m * s.b.n);
        out.extend(preps.into_iter().chain([mm]).map(|d| d.choice(c)));
        if s.ks > 1 {
            let st = [s.ks, s.strip[1]];
            let r = split_red_draft(true, s.b.m, s.b.n, st, &epi, p + 1, s.red_blk);
            out.push(r.choice(c));
        }
        Some(())
    };
    add(false, |tr, m| pick_site(tr, m, false))?;
    add(true, |tr, m| pick_site(tr, m, true))?;
    (!out.is_empty()).then_some(out)
}
