//! Scoped knob resolution tests across attention rules.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::dev;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{Dim, Graph, Op};
use tessera_lower::{Device, Error, Shape, Term, Unsupported, lower, select};
use tessera_testkit::graphs;

const CUDA: [&str; 3] = ["cuda", "sm_120", "sm_121"];
const METAL: [&str; 3] = ["metal", "apple9", "apple8"];

fn tuned(be: &str, arch: &str, rule: &str, sp: &str) -> Device {
    let mut d = dev(be, arch, 0, 0.0).favoring(rule);
    if !sp.is_empty() {
        d.knobs.parse(sp).unwrap();
    }
    d
}

struct Probe<'a>(&'a Graph, [&'a str; 3], &'a str);

impl Probe<'_> {
    fn step(
        &self,
        sz: &[(DimName, u64)],
        chip: &str,
        sp: &str,
    ) -> Option<(u64, Shape, usize, String)> {
        let (r, k) = self.2.split_once('/').unwrap_or((self.2, self.2));
        let p = lower(self.0, 0, sz, &tuned(self.1[0], chip, r, sp)).unwrap();
        p.steps.iter().find(|s| s.kernel.name() == k).map(|s| {
            (
                s.kernel.identity().1,
                s.launches()[0].shape,
                s.kernel.needs().group_threads,
                s.kernel.source().entry().to_owned(),
            )
        })
    }

    fn sig(&self, sz: &[(DimName, u64)], chip: &str, sp: &str) -> Option<(u64, Shape)> {
        self.step(sz, chip, sp).map(|(id, sh, _, _)| (id, sh))
    }

    fn check(&self, h: &[(DimName, u64)], m: &[(DimName, u64)], sp: &str) {
        let [_, c0, c1] = self.1;
        assert_ne!(self.sig(h, c0, "").unwrap(), self.sig(h, c0, sp).unwrap());
        assert_eq!(self.sig(h, c1, "").unwrap(), self.sig(h, c1, sp).unwrap());
        assert_eq!(self.sig(m, c0, "").unwrap(), self.sig(m, c0, sp).unwrap());
    }

    fn gate(&self, h: &[(DimName, u64)], m: &[(DimName, u64)], sp: &str) {
        let [_, c0, c1] = self.1;
        assert!(self.sig(h, c0, sp).is_none());
        assert!(self.sig(h, c1, sp).is_some() && self.sig(m, c0, sp).is_some());
    }
}

fn d2() -> [Dim; 2] {
    [Dim::bounded(Seqs, 4), Dim::bounded(Context, 64)]
}

fn d3(c: u64) -> [Dim; 3] {
    [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 128),
        Dim::bounded(Context, c),
    ]
}

#[test]
fn flash_attend_scope() {
    let g = graphs::attention(&d3(128), [4, 4, 64]);
    let ways = |c, r, sp| {
        let sz = [(Seqs, 2), (Rows, r), (Context, 64)];
        select(&g, 0, &sz, &tuned("cuda", c, "flash", sp))
            .unwrap()
            .ways["flash"]
            .len()
    };
    let f = "flash:bk=16,rows=64..64,chip=sm_120";
    assert!(ways("sm_120", 64, f) < ways("sm_120", 64, ""));
    assert_eq!(ways("sm_121", 64, f), ways("sm_121", 64, ""));
    assert_eq!(ways("sm_120", 32, f), ways("sm_120", 32, ""));

    let a = "attend:threads=128,rows=8..8,chip=sm_120";
    let (h, m) = (
        [(Seqs, 2), (Rows, 8), (Context, 16)],
        [(Seqs, 2), (Rows, 4), (Context, 16)],
    );
    Probe(&g, CUDA, "attend").check(&h, &m, a);
    let rg = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [4, 2, 64], 32, 4);
    let (h, m) = (
        [(Seqs, 4), (Context, 32), (Rows, 8)],
        [(Seqs, 4), (Context, 32), (Rows, 4)],
    );
    Probe(&rg, CUDA, "attend/attend_rows").check(&h, &m, a);

    let pg = graphs::packed_attention(&[Dim::bounded(Rows, 16)], [2, 1, 768]);
    let pp = Probe(&pg, CUDA, "attend/attend_packed");
    let pw = "attend:threads=1024,rows=8..8,chip=sm_120";
    let (_, shape, thr, entry) = pp.step(&[(Rows, 8)], "sm_120", pw).expect("packed 1024");
    assert_eq!((shape, thr), (Shape::grid((16, 1), 1024), 1024));
    assert!(entry.ends_with("_t1024"), "unexpected packed entry {entry}");
    for (rows, chip, sp) in [(8, "sm_120", ""), (4, "sm_120", pw), (8, "sm_121", pw)] {
        let (_, shape, thr, entry) = pp.step(&[(Rows, rows)], chip, sp).expect("packed 512");
        assert_eq!(
            (shape, thr),
            (Shape::grid((2 * rows as usize, 1), 512), 512)
        );
        assert!(entry.ends_with("_t512"), "unexpected packed entry {entry}");
    }
}

#[test]
fn delta_knobs_scope() {
    let wg = graphs::delta(&d2(), [4, 2, 16]);
    let (h, m) = ([(Seqs, 2), (Context, 24)], [(Seqs, 2), (Context, 16)]);
    Probe(&wg, CUDA, "delta").check(&h, &m, "delta:threads=256,rows=48..48,chip=sm_120");
    let rg = graphs::ragged_delta(4, [4, 2, 16, 8], 64);
    let sp = "delta:threads=256,rows=12..12,chip=sm_120";
    Probe(&rg, CUDA, "delta/delta_rows").check(&[(Rows, 12)], &[(Rows, 8)], sp);
}

#[test]
fn listed_knobs_scope() {
    let fg = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [2, 1, 160], 32, 4);
    let h = [(Seqs, 4), (Context, 32), (Rows, 6)];
    let m = [(Seqs, 4), (Context, 32), (Rows, 4)];
    let fp = Probe(&fg, CUDA, "listed_fused/listed_attend");
    fp.check(&h, &m, "listed_fused:warps=4,rows=6..6,chip=sm_120");
    fp.gate(&h, &m, "listed_fused:reg_slots=4,rows=6..6,chip=sm_120");

    let sg = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [2, 1, 64], 512, 4);
    let h = [(Seqs, 4), (Context, 512), (Rows, 8)];
    let m = [(Seqs, 4), (Context, 512), (Rows, 4)];
    let sp = Probe(&sg, METAL, "listed_split");
    sp.check(&h, &m, "listed_split:splits=8,rows=8..8,chip=apple9");
    sp.gate(&h, &m, "listed_split:row_cap=4,rows=8..8,chip=apple9");
}

#[test]
fn indexer_knobs_scope() {
    let wg = graphs::indexer(&d2(), [2, 160]);
    let (h, m) = ([(Seqs, 2), (Context, 8)], [(Seqs, 2), (Context, 4)]);
    let wp = Probe(&wg, CUDA, "indexer/indexer_warp");
    wp.check(&h, &m, "indexer:warps=4,rows=16..16,chip=sm_120");
    wp.gate(&h, &m, "indexer:reg_slots=4,rows=16..16,chip=sm_120");

    let rg = graphs::indexer(&d3(64), [2, 160]);
    let h = [(Seqs, 2), (Context, 8), (Rows, 64)];
    let m = [(Seqs, 2), (Context, 8), (Rows, 16)];
    let sp = "indexer:warps=4,rows=64..64,chip=sm_120";
    Probe(&rg, CUDA, "indexer/indexer_warp").check(&h, &m, sp);
}

#[test]
fn wide_head_needs_group() {
    let lowered = |width, limit| {
        let pg = graphs::packed_attention(&[Dim::bounded(Rows, 16)], [2, 1, width]);
        let mut d = tuned("cuda", "sm_120", "attend", "");
        d.platform.limits.group_threads = limit;
        lower(&pg, 0, &[(Rows, 8)], &d).err()
    };
    assert!(lowered(1152, 1024).is_none());
    for (width, limit) in [(2560, 1024), (1152, 512)] {
        let e = lowered(width, limit);
        let Some(Error::Unsupported(Unsupported::Uncovered(u))) = &e else {
            panic!("{e:?}")
        };
        assert!(matches!(u.term, Term::Op(Op::Attend(_))), "{e:?}");
    }
}
