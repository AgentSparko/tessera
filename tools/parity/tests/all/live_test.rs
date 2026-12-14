use tessera_engine::testing::{host_settings, open_engine, toy_decoder};
use tessera_engine::{Batch, Fair, Recipe, qwen35};
use tessera_parity::live_sequences;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn dense_matches_fresh() {
    let (g, w) = toy_decoder(2, 48, 31);
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 32);
}

#[test]
fn recurrent_matches_fresh() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    let g = qwen35::stepper(&c);
    let w = weights(&g, &mut Noise(43));
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 64);
}

#[test]
fn sliding_window_resets() {
    let mut c = tessera_models::gemma4::small();
    (c.stack.max_seqs, c.stack.max_context, c.window) = (2, 32, 4);
    let mut g = tessera_models::gemma4::stepper::<tessera_trace::Linear>(&c);
    for d in &mut g.dims {
        if d.name == tessera_graph::DimName::Rows {
            d.size = tessera_graph::Size::Bounded(4);
        }
    }
    assert_eq!(tessera_lower::sliding_ring_slack(&g), 4);
    let w = weights(&g, &mut Noise(47));
    let open = || open_engine(&g, &w, 32, &Recipe::default(), &host_settings());
    let (mut e, mut f) = (open(), open());
    let (mut b, mut bf) = (
        Batch::new(&mut e, Box::new(Fair)),
        Batch::new(&mut f, Box::new(Fair)),
    );
    let (id, fid) = (b.live_open().unwrap(), bf.live_open().unwrap());
    let first: [u32; 8] = [1, 3, 5, 2, 7, 4, 9, 6];
    let next: [u32; 5] = [11, 8, 4, 2, 1];
    b.live_set(id, &first[..2]).unwrap();
    let mark = b.live_mark(id).unwrap();
    b.live_set(id, &first).unwrap();
    // Non-zero rewind past the sliding window still fails.
    let err = b.live_rewind(id, mark).unwrap_err().to_string();
    assert!(err.contains("sliding window"), "{err}");
    // Disjoint prefix forces full reset and matches fresh engine.
    assert_eq!(b.live_set(id, &next).unwrap(), 0);
    bf.live_set(fid, &next).unwrap();
    let ids: Vec<u32> = (0..c.stack.vocab as u32).collect();
    let (got, want) = (
        b.live_peek(id, &ids).unwrap(),
        bf.live_peek(fid, &ids).unwrap(),
    );
    assert!(max_abs_diff(&got, &want) < 1e-5);
    // Resetting peak lets a subsequent small rewind succeed.
    b.live_set(id, &next[..3]).unwrap();
    let m2 = b.live_mark(id).unwrap();
    b.live_set(id, &next).unwrap();
    b.live_rewind(id, m2).unwrap();
    assert_eq!(b.live_tokens(id).unwrap(), &next[..3]);
}
