//! Nemotron-H bundle rule resolution, transpose offer, and EXLR8 padding tests.

use super::{adjust_padded_ffn, rules, wrap_offer};
use std::collections::HashMap;
use tessera_bundle_core::names::resolve;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::nemotron_h::{Config, program, program_rotated};
use tessera_engine::trellis::{self, Codebook};
pub(super) struct Mem(pub(super) Vec<Slice>, pub(super) HashMap<String, Vec<f32>>);
impl Offer for Mem {
    fn slices(&self) -> Vec<Slice> {
        self.0.clone()
    }
    fn input_scale(&self, n: &str) -> Option<f32> {
        let i = self.0.iter().position(|s| s.name == n)?;
        Some((i + 1) as f32 * 0.125)
    }
    fn floats(&self, n: &str) -> Result<Vec<f32>, CpError> {
        self.1
            .get(n)
            .cloned()
            .ok_or_else(|| CpError::Missing(n.into()))
    }
    fn packed(&self, _: &str) -> Result<Vec<u8>, CpError> {
        Err(CpError::DType("mem".into()))
    }
}
#[test]
fn bf16_and_exlr8_resolve() {
    let mut c = Config::small();
    c.stack.hidden = 128;
    let (h, ffn, sh, df) = (128usize, 32usize, 32usize, 48usize);
    let (e, hd, kh, nh, mh) = (4usize, 8usize, 2usize, 4usize, 4usize);
    let (inner, conv) = (mh * 8, mh * 8 + 32);
    let (bf, f32s) = (Stored::BF16, Stored::F32);
    let mk = |n: &str, s: &[usize], stored: Stored| Slice {
        name: n.into(),
        shape: s.to_vec(),
        stored,
    };
    let mut raw = vec![
        mk("llm.model.embed_tokens.weight", &[64, h], bf),
        mk("llm.model.norm.weight", &[h], bf),
        mk("llm.lm_head.weight", &[64, h], bf),
    ];
    for l in 0..4 {
        raw.push(mk(&format!("llm.model.layers.{l}.norm.weight"), &[h], bf));
    }
    let items: &[(usize, &str, &[usize], Stored)] = &[
        (0, "in_proj.weight", &[inner + conv + mh, h], bf),
        (0, "conv1d.weight", &[conv, 1, 4], bf),
        (0, "conv1d.bias", &[conv], bf),
        (0, "_fp32_params.dt_bias", &[mh], f32s),
        (0, "_fp32_params.A_log", &[mh], f32s),
        (0, "_fp32_params.D", &[mh], f32s),
        (0, "norm.weight", &[inner], bf),
        (0, "out_proj.weight", &[h, inner], bf),
        (1, "gate.weight", &[e, h], bf),
        (1, "gate.e_score_correction_bias", &[e], f32s),
        (1, "experts.gate_and_up_projs", &[e, h, ffn], bf),
        (1, "experts.down_projs", &[e, ffn, h], bf),
        (1, "shared_experts.up_proj.weight", &[sh, h], bf),
        (1, "shared_experts.down_proj.weight", &[h, sh], bf),
        (2, "q_proj.weight", &[nh * hd, h], bf),
        (2, "k_proj.weight", &[kh * hd, h], bf),
        (2, "v_proj.weight", &[kh * hd, h], bf),
        (2, "o_proj.weight", &[h, nh * hd], bf),
        (3, "up_proj.weight", &[df, h], bf),
        (3, "down_proj.weight", &[h, df], bf),
    ];
    for &(l, suf, s, st) in items {
        raw.push(mk(&format!("llm.model.layers.{l}.mixer.{suf}"), s, st));
    }
    let key = "llm.model.layers.1.mixer.experts.gate_and_up_projs".to_string();
    let vals: Vec<f32> = (0..e * h * ffn).map(|i| i as f32).collect();
    let offer = wrap_offer(Box::new(Mem(
        raw.clone(),
        HashMap::from([(key.clone(), vals)]),
    )));
    let r = rules(&c, &offer.slices());
    assert!(resolve(&program(&c), &offer.slices(), &[&r]).is_ok());
    assert_eq!(offer.floats(&key).unwrap()[1], ffn as f32);
    let q = "llm.model.layers.2.mixer.q_proj.weight";
    let g = |n: &str| offer.input_scale(n);
    let i = raw.iter().position(|s| s.name == q).unwrap();
    let want = Some((i + 1) as f32 * 0.125);
    assert_eq!([g(&key), g(q), g("missing")], [None, want, None]);
    let (mut c_rot, pad) = (c.clone(), 128usize);
    let tf = Stored::Form(trellis::form_for_half(6, Codebook::Mul1).unwrap());
    let sf = Stored::Form(trellis::turned_for_half(8, Codebook::Mul1).unwrap());
    raw.retain(|s| !s.name.contains("experts"));
    for &(suf, s, st) in &[
        ("experts.signs_in", &[h][..], bf),
        ("experts.signs_out", &[h], bf),
        ("experts.up.weight", &[e, pad, h], tf),
        ("experts.up.su", &[e, h], bf),
        ("experts.up.sv", &[e, pad], bf),
        ("experts.down.weight", &[e, h, pad], tf),
        ("experts.down.su", &[e, pad], bf),
        ("experts.down.sv", &[e, h], bf),
        ("shared_experts.up_proj.weight", &[sh, h], sf),
        ("shared_experts.down_proj.weight", &[h, sh], sf),
    ] {
        raw.push(mk(&format!("llm.model.layers.1.mlp.{suf}"), s, st));
    }
    adjust_padded_ffn(&mut c_rot, &raw);
    assert_eq!(c_rot.stack.ffn, pad as u64);
    let r2 = rules(&c_rot, &raw);
    assert!(resolve(&program_rotated(&c_rot), &raw, &[&r2]).is_ok());
}
