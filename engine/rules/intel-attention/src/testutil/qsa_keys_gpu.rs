//! Intel hardware parity runners for `qk_keys` against `plan_qsa_keys` and CPU.

use super::qsa_keys_harness::{
    EXLR8, assert_keys, entries, plan_sizes, ragged_at_rows, sample, whole_at,
};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Pick, Plan, Settings};
use tessera_run::open;

fn check_indices(got: &Tensor, want: &Tensor, max_miss_pct: usize, tag: &str) {
    let (g, w) = (got.indices().unwrap(), want.indices().unwrap());
    assert_eq!(g.len(), w.len(), "{tag}: length mismatch");
    let picks = got.shape.last().copied().unwrap_or(1).max(1);
    let rows = g.len() / picks;
    let misses = g
        .chunks(picks)
        .zip(w.chunks(picks))
        .filter(|(a, b)| {
            let (mut x, mut y) = (a.to_vec(), b.to_vec());
            x.sort_unstable();
            y.sort_unstable();
            x != y
        })
        .count();
    assert!(
        misses * 100 <= rows * max_miss_pct,
        "{tag}: {misses}/{rows} rows disagreed"
    );
}

/// Settings for Intel hardware parity runs.
pub fn intel_settings() -> Settings {
    Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    }
}

#[allow(clippy::too_many_arguments, reason = "gpu parity pair args")]
fn run_gpu_pair(
    g: &Graph,
    sizes: &[(DimName, u64)],
    layout: &'static dyn Layout,
    bf16: bool,
    settings: &Settings,
    seed: u64,
    ragged: bool,
    tag: &str,
) {
    let (w, ins) = sample(g, sizes, seed);
    let want = if ragged {
        run_kept(g, &w, &mut Store::default(), 0, &ins).unwrap()
    } else {
        run(g, &w, 0, &ins).unwrap()
    };
    let form = Some(if bf16 { BF16_FORM } else { F32_FORM });
    let (p, pb) = (
        plan_sizes(g, sizes, layout, form, None),
        plan_sizes(g, sizes, layout, form, Some("qsa_keys")),
    );
    assert_keys(&p, "qk_keys");
    assert!(entries(&pb).iter().any(|e| e.starts_with("plan_qsa_keys")));
    let run_one = |plan: Plan| {
        let ts = [plan.table, plan.index_table];
        let mut r = open(plan, settings).unwrap();
        if ragged {
            for t in ts.into_iter().flatten() {
                let pages: Vec<u8> = (0..t.len as u32).flat_map(u32::to_le_bytes).collect();
                r.held_mut().upload(t, &pages).unwrap();
            }
        }
        for (i, t) in w.iter().enumerate() {
            r.load(i as u32, t.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        (r.run(&views).unwrap().remove(0), r.device().to_string())
    };
    let ((got, dev), (base, _)) = (run_one(p), run_one(pb));
    check_indices(&got, &base, 0, &format!("{tag} {dev} vs gpu-base"));
    check_indices(&got, &want[0], 1, &format!("{tag} {dev} vs cpu"));
}

pub fn keys_parity_whole(settings: &Settings) {
    for &bf16 in &[false, true] {
        for &mrope in &[None, EXLR8] {
            let g = whole_at(8192, 128, 4, 64, mrope);
            run_gpu_pair(
                &g,
                &[(Seqs, 2), (Context, 8192)],
                kept::DENSE,
                bf16,
                settings,
                5,
                false,
                &format!("whole bf16={bf16} mrope={mrope:?}"),
            );
        }
    }
}

pub fn keys_parity_ragged(settings: &Settings) {
    let paged = kept::named("paged").expect("paged layout");
    for layout in [kept::DENSE, paged, &kept::PAGED16] {
        for &bf16 in &[false, true] {
            let g = ragged_at_rows(4096, 128, 4, 64, EXLR8, false, 512);
            run_gpu_pair(
                &g,
                &[(Seqs, 1), (Context, 4096), (Rows, 512)],
                layout,
                bf16,
                settings,
                11,
                true,
                &format!("ragged {} bf16={bf16}", layout.name()),
            );
        }
    }
}
