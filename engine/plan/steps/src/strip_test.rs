//! Unit tests for L2-resident row-strip region discovery.

use crate::kernel::{RowPlan, pick_strip_rows};
use crate::strip::{StripOp, StripVal, StripValRef as Ref, build_strip_plan as plan};

fn parse_vals(s: &str, m: usize) -> Vec<StripVal> {
    s.split_whitespace()
        .map(|tok| {
            let (k, n): (&str, usize) = (&tok[..1], tok[1..].parse().unwrap());
            let plain = matches!(k, "i" | "t" | "o" | "m" | "n");
            let d = if k == "w" { 1 } else { 4 };
            let len = if plain { n * m } else { n / d };
            StripVal {
                bytes: if plain { len * 4 } else { n },
                len,
                temp: matches!(k, "t" | "o" | "p"),
                sliceable: !matches!(k, "w" | "n"),
                mutable: k == "m",
                output: k == "o",
                plain,
                elem_bytes: usize::from(plain) * 4,
                form: None,
            }
        })
        .collect()
}

fn parse_ops(s: &str, m: usize) -> Vec<StripOp<'static>> {
    let list = |p: &str| p.split(',').map(|x| x.parse().unwrap()).collect();
    s.split_whitespace()
        .map(|tok| {
            let p: Vec<_> = tok.split(':').collect();
            let u = |i: usize| -> usize { p[i].parse().unwrap() };
            let ms: Vec<u16> = p[3].split(',').map(|x| x.parse().unwrap()).collect();
            let plan = (u(2) > 0).then_some(RowPlan {
                rows: if p[0] == "m" { m } else { u(0) },
                align: u(1),
                min_rows: u(2),
                row_reads: ms[0],
                packed_reads: ms[1],
                packed_writes: ms[2],
                stream_reads: ms[3],
                stream_writes: ms[4],
            });
            StripOp {
                zone: 0,
                plan,
                kernel: None,
                reads: list(p[4]),
                writes: list(p[5]),
            }
        })
        .collect()
}

#[test]
fn strip_cases() {
    let sl = |of, skip, len| Ref::Slice { of, skip, len };
    for line in include_str!("strip_cases.txt").lines() {
        let f: Vec<_> = line.split('|').collect();
        let u = |i: usize| -> usize { f[i].parse().unwrap() };
        let got = plan(&parse_ops(f[3], u(1)), &parse_vals(f[2], u(1)), u(4));
        assert_eq!(got.as_ref().map_or(0, |p| p.regions[0][0][0].rows), u(5));
        if f[0] == "hc512" {
            let p = got.unwrap();
            let (r, rd) = (&p.regions[0], &p.regions[0][1][0].reads);
            assert_eq!([p.regions.len(), r.len(), r[0].len()], [1, 4, 7]);
            assert_eq!(p.edges, (0..27).map(|i| (i, i + 1)).collect::<Vec<_>>());
            assert!(!p.interior()[0] && p.interior()[1..].iter().all(|&x| x));
            assert!(rd[0] == sl(0, 4194304, 4194304) && rd[3] == Ref::Keep(3));
        } else if f[0] == "tail" {
            let ls: Vec<_> = got.unwrap().regions[0].iter().map(|s| s[0].rows).collect();
            assert_eq!(ls, [512, 512, 1]);
        } else if f[0] == "mult" {
            let p = got.unwrap();
            let (s0, s1) = (&p.regions[0][0], &p.regions[0][1]);
            assert_eq!([s0[0].rows, s0[1].rows], [256, 768]);
            assert!(p.edges.contains(&(0, 1)) && p.edges.contains(&(1, 2)));
            assert!(s1[0].reads[0] == sl(0, 2097152, 2097152));
            assert!(s1[1].writes[0] == sl(3, 3072, 3072));
        }
    }
    let pk = |r, min, st: &[(usize, usize)]| {
        pick_strip_rows(r, 128, 128, min, 22_000_000, |s| {
            st.iter().map(|&(a, w)| a * s / r + w).max()
        })
    };
    assert_eq!(pk(2048, 128, &[(84_410_368, 0), (17_301_504, 2_260_992)]), Some(512));
    assert_eq!(pk(512, 128, &[(21_102_592, 0)]), None);
    assert_eq!(pk(1664, 256, &[(45_000_000, 0)]), Some(640));
    assert_eq!(pk(640, 256, &[(30_000_000, 0)]), Some(384));
}
