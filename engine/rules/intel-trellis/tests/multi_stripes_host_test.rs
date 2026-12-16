//! Host parity of multi-row dense decode against one-row launches.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_intel_trellis::testutil::{b70_preset, multi_host, ocloc_multi_gate};
use tessera_lower::form::{F32_FORM, Pins, named};
use tessera_lower::{Device, lower};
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

const SHAPES: [(&str, u64, u64); 3] = [
    ("k2560_n128", 2560, 128),
    ("k128_n2560", 128, 2560),
    ("k2560_n2560", 2560, 2560),
];

fn form_name(k2: u32, book: u32) -> String {
    let kname = match k2 {
        4 => "2",
        6 => "3",
        8 => "4",
        _ => panic!("k2={k2}"),
    };
    let book_name = match book {
        0 => "",
        1 => "_mul1",
        2 => "_pmcgx",
        _ => panic!("book={book}"),
    };
    format!("trellis_k{kname}{book_name}")
}

fn planned_entries(k2: u32, book: u32, m: usize, k: u64, n: u64) -> Vec<String> {
    let form = named(&form_name(k2, book)).expect("a trellis form");
    let pins = Pins::all(form).activations(F32_FORM).outputs(F32_FORM);
    let dev = Device::default()
        .on(b70_preset())
        .pinned(pins)
        .favoring("intel_trellis_mma");
    let g = linear(&[Dim::bounded(Rows, 16)], k, n);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("a plan");
    plan.steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

fn stripes_in(entry: &str) -> usize {
    let Some(rest) = entry.split("_s").nth(1) else {
        return 1;
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().expect("stripe digits")
}

fn plan_stripes(k2: u32, book: u32) -> [usize; 3] {
    SHAPES.map(|(_, k, n)| {
        let one = planned_entries(k2, book, 1, k, n);
        let s = stripes_in(&one[0]);
        let suffix = if s > 1 {
            format!("_s{s}")
        } else {
            String::new()
        };
        assert_eq!(
            one[0],
            format!("intel_trellis_k{k2}_b{book}_r1{suffix}"),
            "one-row entry k={k} n={n}"
        );
        assert_eq!(one.len() == 2, s > 1, "one-row reduce k={k} n={n}");
        for m in [2usize, 3, 4, 5, 8, 16] {
            let multi = planned_entries(k2, book, m, k, n);
            let rows = m.next_power_of_two();
            assert!(
                multi[0].contains(&format!("_r{rows}")) && multi[0].contains(&format!("_m{rows}")),
                "multi entry m={m} k={k} n={n}: {multi:?}"
            );
            assert_eq!(stripes_in(&multi[0]), s, "stripes m={m} k={k} n={n}");
            assert_eq!(multi.len() == 2, s > 1, "reduce m={m} k={k} n={n}");
        }
        s
    })
}

#[test]
fn multi_stripes_host() {
    let combos = [
        (4u32, 2u32, 0u32),
        (6, 2, 0),
        (8, 2, 0),
        (8, 0, 0),
        (8, 1, 0),
        (8, 2, 7),
    ];
    let jobs: Vec<_> = combos
        .iter()
        .map(|&(k2, book, flag)| (k2, book, flag, plan_stripes(k2, book)))
        .collect();
    multi_host::run_host_parity(&jobs);
}

#[test]
fn multi_stripes_ocloc_gate() {
    ocloc_multi_gate();
}
