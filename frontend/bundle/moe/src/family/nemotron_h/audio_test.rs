//! Nemotron-3.5-Transcribe audio stage rules and CTC transpose offer tests.

use super::audio::{CtcOffer, stage_rules};
use super::nemotron_h_test::Mem;
use std::collections::HashMap;
use tessera_bundle_core::names::resolve;
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::Linear;
use tessera_engine::nemotron_transcribe::{
    AsrConfig, AudioConfig, CtcConfig, DiarConfig, ProjConfig, asr_program, ctc_program,
    diar_program, proj_program,
};
fn sl(name: String, shape: &[usize]) -> Slice {
    Slice {
        name,
        shape: shape.to_vec(),
        stored: Stored::BF16,
    }
}
fn add_all(raw: &mut Vec<Slice>, p: &str, names: &str, sh: &[usize]) {
    raw.extend(names.split_whitespace().map(|s| sl(format!("{p}.{s}"), sh)));
}
#[test]
fn audio_stages_resolve() {
    let acfg = AudioConfig {
        asr: AsrConfig::small(),
        diar: DiarConfig::small(),
        proj: ProjConfig::small(),
        ctc: CtcConfig::small(),
        audio_token_id: 131_072,
    };
    let (mut raw, ah, af) = (Vec::new(), 32usize, 64usize);
    let (p_asr, p_diar, p_ctc) = (
        "perception.encoder.asr_encoder",
        "perception.encoder.diarization_model.encoder",
        "ctc_timestamp.decoder.transformer",
    );
    raw.push(sl(format!("{p_asr}.pre_encode.proj.weight"), &[ah, ah]));
    let norms = "embed_norm.weight embed_norm.bias final_norm.weight final_norm.bias";
    for p in [p_asr, p_diar, p_ctc] {
        add_all(&mut raw, p, norms, &[ah]);
    }
    let vh = "norm1.weight norm1.bias attn.out_proj.bias norm2.weight norm2.bias ffn.net.3.bias";
    let qk_n = "attn.q_norm.weight attn.q_norm.bias attn.k_norm.weight attn.k_norm.bias";
    for l in 0..2 {
        for (base, f, qk) in [(p_asr, af, true), (p_diar, af, false), (p_ctc, 16, true)] {
            let p = format!("{base}.layers.{l}");
            add_all(&mut raw, &p, vh, &[ah]);
            raw.extend([
                sl(format!("{p}.attn.w_qkv.weight"), &[3 * ah, ah]),
                sl(format!("{p}.attn.out_proj.weight"), &[ah, ah]),
                sl(format!("{p}.ffn.net.0.weight"), &[f, ah]),
                sl(format!("{p}.ffn.net.0.bias"), &[f]),
                sl(format!("{p}.ffn.net.3.weight"), &[ah, f]),
            ]);
            if qk {
                add_all(&mut raw, &p, qk_n, &[8]);
            }
        }
    }
    let sm = "perception.encoder.diarization_model.sortformer_modules";
    for (p, s, sh) in [
        (sm, "encoder_proj.weight", &[16, ah][..]),
        (sm, "encoder_proj.bias", &[16]),
        (sm, "subpixel_upsample.weight", &[64, 48]),
        (sm, "subpixel_upsample.bias", &[64]),
        (sm, "first_hidden_to_hidden.weight", &[16, 16]),
        (sm, "first_hidden_to_hidden.bias", &[16]),
        (sm, "single_hidden_to_spks.weight", &[4, 16]),
        (sm, "single_hidden_to_spks.bias", &[4]),
        ("perception", "encoder.asr_norm.weight", &[ah]),
        ("perception", "encoder.asr_norm.bias", &[ah]),
        ("perception", "encoder.diar_norm.weight", &[4]),
        ("perception", "encoder.diar_norm.bias", &[4]),
        ("perception", "proj.weight", &[64, ah]),
        ("perception", "proj.bias", &[64]),
        ("ctc_timestamp.decoder", "upsample.weight", &[ah, ah, 2]),
        ("ctc_timestamp.decoder", "upsample.bias", &[ah]),
        (
            "ctc_timestamp.decoder",
            "decoder_layers.0.weight",
            &[64, ah],
        ),
        ("ctc_timestamp.decoder", "decoder_layers.0.bias", &[64]),
    ] {
        raw.push(sl(format!("{p}.{s}"), sh));
    }
    let up = "ctc_timestamp.decoder.upsample.weight".to_string();
    let vals: Vec<f32> = (0..ah * ah * 2).map(|i| i as f32).collect();
    let mem = Mem(raw.clone(), HashMap::from([(up.clone(), vals)]));
    let ctc = CtcOffer::wrap(&mem);
    assert_eq!(
        ctc.floats(&up).unwrap()[(ah + 2) * ah + 1],
        ((ah + 2) * 2 + 1) as f32
    );
    let [ar, dr, pr, cr] = stage_rules(&acfg);
    assert!(resolve(&asr_program::<Linear>(&acfg.asr), &raw, &[&ar]).is_ok());
    assert!(resolve(&diar_program::<Linear>(&acfg.diar), &raw, &[&dr]).is_ok());
    assert!(resolve(&proj_program::<Linear>(&acfg.proj), &raw, &[&pr]).is_ok());
    assert!(resolve(&ctc_program::<Linear>(&acfg.ctc), &ctc.slices(), &[&cr]).is_ok());
    let b = "ctc_timestamp.decoder.upsample.bias";
    let i = raw.iter().position(|s| s.name == b).unwrap();
    let want = Some((i + 1) as f32 * 0.125);
    let g = |n: &str| ctc.input_scale(n);
    assert_eq!([g(&up), g(b), g("missing")], [None, want, None]);
}
