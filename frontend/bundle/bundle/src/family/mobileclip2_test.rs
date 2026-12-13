//! MobileCLIP2-B and RepRTA golden parity against Ultralytics.
use super::mobileclip2::MobileClip2;
use std::path::Path;
use tessera_checkpoint::File;
use tessera_engine::{Pick, Settings};
use tessera_testkit::{cosine_f32, max_abs_diff};
const L: &str = "person,car,truck,bicycle,motorcycle,dog,cat,bird,package,paper bag,wheelie bin,backpack,ball,toy";
#[test]
fn matches_ultralytics() {
    let mut s = Settings::default();
    assert!(MobileClip2::open(Path::new("/no/m.ts"), None, &s).is_err());
    let p = |f| Path::new("/tmp/yoloe-research").join(f);
    let (ts, tok) = (p("mobileclip2_b.ts"), p("mobileclip2_tokenizer.json"));
    let gp = p("mobileclip2_golden.safetensors");
    let (Ok(g), true) = (File::open(&gp), ts.is_file() && tok.is_file()) else {
        return;
    };
    let (cr, tr) = (g.floats("clip_ref").unwrap(), g.floats("tpe_ref").unwrap());
    let r = MobileClip2::load_reprta(&g, "reprta").unwrap();
    let ls: Vec<_> = L.split(',').collect();
    let raw = g.bytes("tokens").unwrap();
    let (ch, _) = raw.as_chunks::<4>();
    let ws: Vec<_> = ch.iter().copied().map(u32::from_le_bytes).collect();
    let run = |path: &Path, cfg: &Settings| {
        let mut m = MobileClip2::open(path, Some(&tok), cfg).unwrap();
        let got: Vec<_> = ls.iter().flat_map(|l| m.tokenize(l).unwrap()).collect();
        assert!(ws.iter().copied().filter(|&x| x != 0).eq(got));
        let c: Vec<f32> = m.encode(&ls).unwrap().into_iter().flatten().collect();
        let t: Vec<f32> = c.chunks(512).flat_map(|v| r.apply(v)).collect();
        assert!(max_abs_diff(&c, &cr) < 1e-5 && cosine_f32(&c, &cr) > 0.99999);
        assert!(max_abs_diff(&t, &tr) < 1e-5 && cosine_f32(&t, &tr) > 0.99999);
        c
    };
    run(&ts, &s);
    s.backend = Pick::Cpu;
    let cc = run(&ts, &s);
    let sf = p("mobileclip2_text.safetensors");
    assert!(!sf.is_file() || max_abs_diff(&run(&sf, &s), &cc) == 0.0);
}
