//! Host parity of multi-row dense decode against one-row launches.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_intel_trellis::testutil::multi_host::{self, SERVED, Stripes, dense_form, stripes_in};
use tessera_intel_trellis::testutil::{b70_preset, ocloc_multi_gate};
use tessera_lower::form::{BF16_FORM, Pins, named};
use tessera_lower::{Device, Shape, Step, lower};
use tessera_testkit::graphs::linear;

macro_rules! parity_test {
    ($($name:ident),+ $(,)?) => {
        $(
            #[test]
            fn $name() {
                tessera_intel_trellis::testutil::$name();
            }
        )+
    };
}

parity_test!(wht_window_parity, narrow_parity, ocloc_ze_info_gates);

/// Each step's entry and `grid.y`, served bf16 activations.
fn planned_entries(k2: u32, book: u32, m: usize, k: u64, n: u64) -> Vec<(String, usize)> {
    let form = named(&dense_form(k2, book)).expect("a trellis form");
    let pins = Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::default()
        .on(b70_preset())
        .pinned(pins)
        .favoring("intel_trellis_mma");
    let g = linear(&[Dim::bounded(Rows, 16)], k, n);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("a plan");
    let y = |s: &Step| match s.launches()[0].shape {
        Shape::Grid { down, .. } => down,
        _ => 0,
    };
    let steps = plan.steps.iter();
    steps
        .map(|s| (s.kernel.entry().to_string(), y(s)))
        .collect()
}

/// Stripes per served shape, checking each plan's row groups.
fn plan_stripes(k2: u32, book: u32) -> Stripes {
    SERVED.map(|(_, k, n)| {
        let one = planned_entries(k2, book, 1, k, n);
        let s = stripes_in(&one[0].0);
        let suffix = if s > 1 {
            format!("_s{s}")
        } else {
            String::new()
        };
        assert_eq!(
            one[0].0,
            format!("intel_trellis_k{k2}_b{book}_r1{suffix}"),
            "one-row entry k={k} n={n}"
        );
        assert_eq!(one.len() == 2, s > 1, "one-row reduce k={k} n={n}");
        let chunk = if book <= 1 && k2 == 6 { 2 } else { 4 };
        for m in 2usize..=16 {
            let multi = planned_entries(k2, book, m, k, n);
            let (entry, y) = &multi[0];
            let rows = m.next_power_of_two();
            assert!(
                entry.contains(&format!("_r{rows}")) && entry.contains(&format!("_m{rows}")),
                "multi entry m={m} k={k} n={n}: {multi:?}"
            );
            assert_eq!(stripes_in(entry), s, "stripes m={m} k={k} n={n}");
            assert_eq!(multi.len() == 2, s > 1, "reduce m={m} k={k} n={n}");
            let want = if s > 1 { s } else { m.div_ceil(chunk) };
            assert_eq!(*y, want, "grid.y m={m} k={k} n={n}");
        }
        s
    })
}

/// One host-parity test per width, book and flag set.
macro_rules! host_test {
    ($($name:ident: $k2:literal, $book:literal, $flag:literal;)*) => {
        $(
            #[test]
            fn $name() {
                host_parity(&[($k2, $book, $flag)]);
            }
        )*
    };
}

// Flags: 1 bf16 in, 2 bf16 out, 4 rotated.
host_test! {
    host_k4_pmcgx: 4, 2, 0;
    host_k6_pmcgx: 6, 2, 0;
    host_k8_pmcgx: 8, 2, 0;
    host_k8_mcg: 8, 0, 0;
    host_k6_mul1: 6, 1, 0;
    host_k8_mul1: 8, 1, 0;
    host_k8_served: 8, 2, 7;
    host_k6_mcg: 6, 0, 4;
}

fn host_parity(combos: &[(u32, u32, u32)]) {
    let jobs: Vec<_> = combos
        .iter()
        .map(|&(k2, book, flag)| (k2, book, flag, plan_stripes(k2, book)))
        .collect();
    multi_host::run_host_parity(&jobs);
}

/// A reordered row five must fail the parity check.
#[test]
fn multi_stripes_host_control() {
    multi_host::run_host_control();
}

#[test]
fn multi_stripes_ocloc_gate() {
    ocloc_multi_gate();
}
