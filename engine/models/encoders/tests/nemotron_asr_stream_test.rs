//! Nemotron-3.5-ASR-Streaming mel, subsampling, encoder, and RNN-T tests.

use std::collections::HashMap;
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Settings, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_encoders::nemotron_asr_stream::decode::{
    PromptDict, offline_mask, pack_offline, pack_stream, prompt_one_hot, rel_pos_embed,
    rel_shift_ids, stable_prefix_len, stream_mask,
};
use tessera_models_encoders::nemotron_asr_stream::mel::MelExtractor;
use tessera_models_encoders::nemotron_asr_stream::{
    BATCH, CACHE_LEN, Config, FRAMES, N1, N2, P0_IN, PAD1, PAD2, POS_LEN, decoder_program,
    encoder_program, joint_program, subsampling_program,
};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::{Graph, Linear, PathSeg};

fn sub_tensors(
    s: &tessera_models_encoders::nemotron_asr_stream::decode::SubInputs,
    ch: usize,
    f3: usize,
) -> Vec<Tensor> {
    vec![
        Tensor::f32(vec![s.p0_in, 1], s.x0.clone()),
        Tensor::u32(vec![s.n1, 9], s.ids0.clone()),
        Tensor::f32(vec![s.n1, 1], s.mask1.clone()),
        Tensor::f32(vec![s.pad1_rows, ch], s.pad1.clone()),
        Tensor::u32(vec![s.n2, 9], s.ids1.clone()),
        Tensor::f32(vec![s.n2, 1], s.mask2.clone()),
        Tensor::f32(vec![s.pad2_rows, ch], s.pad2.clone()),
        Tensor::u32(vec![s.frames, f3, 9], s.ids2.clone()),
        Tensor::f32(vec![s.frames, f3, 1], s.mask3.clone()),
        Tensor::u32(vec![s.c1_ids.len()], s.c1_ids.clone()),
        Tensor::u32(vec![s.c2_ids.len()], s.c2_ids.clone()),
    ]
}

#[test]
fn config_and_prompts() {
    let text = concat!(
        r#"{"architectures":["Nemotron3_5AsrForRNNT"],"model_type":"nemotron3_5_asr","#,
        r#""hidden_act":"relu","vocab_size":13088,"blank_token_id":13087,"#,
        r#""decoder_hidden_size":640,"num_decoder_layers":2,"num_prompts":128,"#,
        r#""default_prompt_id":101,"prompt_intermediate_size":2048,"max_symbols_per_step":10,"#,
        r#""encoder_config":{"hidden_size":1024,"num_hidden_layers":24,"num_attention_heads":8,"#,
        r#""num_key_value_heads":8,"intermediate_size":4096,"num_mel_bins":128,"#,
        r#""subsampling_factor":8,"subsampling_conv_channels":256,"subsampling_conv_kernel_size":3,"#,
        r#""subsampling_conv_stride":2,"conv_kernel_size":9,"sliding_window":57,"#,
        r#""max_position_embeddings":5000,"scale_input":false,"hidden_act":"silu","#,
        r#""default_num_lookahead_tokens":3,"supported_num_lookahead_tokens":[3,0,6,13]}}"#
    );
    let offered = [Offered::parse("config.json", text).unwrap()];
    let mut keys = Keys::new(&offered);
    let cfg = Config::read(&mut keys, 600);
    keys.finish().unwrap();
    assert_eq!(cfg, Config::release(600));
    assert_eq!(cfg.encoder.sub_freq_dims(), [65, 33, 17]);
    assert_eq!(cfg.encoder.sub_out_dim(), 4352);

    let dict = PromptDict::from_json(
        Some(r#"{"prompt_dictionary":{"en":0,"auto":101,"fr-FR":8}}"#),
        101,
    )
    .unwrap();
    assert_eq!(dict.resolve(None).unwrap(), 101);
    assert_eq!(dict.resolve(Some("en")).unwrap(), 0);
    assert_eq!(dict.resolve(Some("FR-fr")).unwrap(), 8);
    assert!(dict.resolve(Some("zz")).is_err());
    assert_eq!(stable_prefix_len("hello\u{FFFD}", 0), 5);
}

#[test]
fn stream_mel_matches_offline() {
    let ext = MelExtractor::new();
    let pcm: Vec<f32> = (0..16_320)
        .map(|i| (i as f32 * 0.043).sin() * 0.3 + (i as f32 * 0.11).cos() * 0.15)
        .collect();
    let (off, valid, total) = ext.offline_mel(&pcm);
    assert_eq!((valid, total), (102, 103));
    assert!(off[valid * 128..].iter().all(|&v| v == 0.0));

    let mut st = ext.stream();
    let mut got = Vec::new();
    let mut pos = 0usize;
    for &step in &[73usize, 199, 513, 1600, 4040, 2345, 7550] {
        let end = (pos + step).min(pcm.len());
        got.extend(st.push(&ext, &pcm[pos..end]));
        pos = end;
    }
    got.extend(st.flush(&ext));
    assert_eq!(got.len(), valid * 128);
    assert!(max_abs_diff(&got, &off[..valid * 128]) < 1e-4);
}

#[test]
fn stream_matches_offline() {
    let c = Config::small();
    let e = &c.encoder;
    let sub_g = subsampling_program(e);
    let enc_g = encoder_program::<Linear>(&c);
    let dec_g = decoder_program(&c);
    let jnt_g = joint_program(&c);

    let (ch, h, layers, heads, hd) = (
        e.subsampling_channels as usize,
        e.hidden as usize,
        e.layers as usize,
        e.heads as usize,
        e.head_dim() as usize,
    );
    let [f1, f2, f3] = e.sub_freq_dims().map(|v| v as usize);
    let cache_cap = e.cache_cap();
    let conv_pad = (e.conv_kernel - 1) as usize;
    let la = e.default_lookahead;
    let chunk_enc = e.chunk_enc_frames(la);
    let first_mels = e.first_chunk_mels(la);
    let step_mels = e.step_chunk_mels(la);
    let total_mels = first_mels + 2 * step_mels;

    let mut rng = Noise(7);
    let mel: Vec<f32> = (0..total_mels * e.mel_bins as usize)
        .map(|_| rng.draw() * 0.25)
        .collect();
    let off_sub = pack_offline(e, &mel, total_mels, total_mels);
    let dev = Device::guess(&Settings::default());
    assert!(
        lower(
            &sub_g,
            0,
            &[
                (P0_IN, off_sub.p0_in as u64),
                (N1, off_sub.n1 as u64),
                (N2, off_sub.n2 as u64),
                (FRAMES, off_sub.frames as u64),
                (PAD1, off_sub.pad1_rows as u64),
                (PAD2, off_sub.pad2_rows as u64),
            ],
            &dev,
        )
        .is_ok()
    );
    assert!(
        lower(
            &enc_g,
            0,
            &[
                (BATCH, 1),
                (FRAMES, chunk_enc as u64),
                (CACHE_LEN, cache_cap as u64),
                (POS_LEN, (2 * chunk_enc + cache_cap - 1) as u64),
            ],
            &dev,
        )
        .is_ok()
    );
    assert!(lower(&dec_g, 0, &[(BATCH, 1)], &dev).is_ok());
    assert!(lower(&jnt_g, 0, &[(BATCH, 1)], &dev).is_ok());

    let sub_ws = weights(&sub_g, &mut Noise(11));
    let enc_ws = weights(&enc_g, &mut Noise(13));
    let off_sub_out = run(&sub_g, &sub_ws, 0, &sub_tensors(&off_sub, ch, f3)).unwrap();
    let off_embeds = off_sub_out[0].floats().unwrap().to_vec();
    let off_frames = off_sub.frames;
    assert_eq!(off_frames, 3 * chunk_enc);

    let oh = prompt_one_hot(0, c.num_prompts as usize);
    let off_k_len = 1 + off_frames;
    let off_pos_len = off_frames + off_k_len - 1;
    let off_enc_in = vec![
        Tensor::f32(vec![1, off_frames, h], off_embeds.clone()),
        Tensor::f32(
            vec![off_pos_len, h],
            rel_pos_embed(off_frames, off_k_len, h),
        ),
        Tensor::u32(
            vec![heads, 1, off_frames, off_k_len],
            rel_shift_ids(heads, off_frames, off_k_len),
        ),
        Tensor::f32(
            vec![1, 1, off_frames, off_k_len],
            offline_mask(off_frames, off_frames, cache_cap, la),
        ),
        Tensor::f32(vec![1, off_frames, 1], vec![1.0; off_frames]),
        Tensor::f32(vec![1, 1, c.num_prompts as usize], oh.clone()),
        Tensor::f32(
            vec![layers, 1, heads, hd, 1],
            vec![0.0; layers * heads * hd],
        ),
        Tensor::f32(
            vec![layers, 1, heads, hd, 1],
            vec![0.0; layers * heads * hd],
        ),
        Tensor::f32(
            vec![layers, 1, conv_pad, h],
            vec![0.0; layers * conv_pad * h],
        ),
    ];
    let off_enc_out = run(&enc_g, &enc_ws, 0, &off_enc_in).unwrap();
    let off_hidden = off_enc_out[0].floats().unwrap().to_vec();
    let off_proj = off_enc_out[1].floats().unwrap().to_vec();

    // Stream the same mel frames in three chunks.
    let mut mel_cache = Vec::new();
    let mut c1 = vec![0.0f32; f1 * ch];
    let mut c2 = vec![0.0f32; f2 * ch];
    let mut k_cache = vec![0.0f32; layers * heads * hd * cache_cap];
    let mut v_cache = vec![0.0f32; layers * heads * hd * cache_cap];
    let mut conv_cache = vec![0.0f32; layers * conv_pad * h];
    let mut valid_cache = 0usize;
    let mut st_embeds = Vec::new();
    let mut st_hidden = Vec::new();
    let mut st_proj = Vec::new();
    let mut m_off = 0usize;
    for (ci, &mlen) in [first_mels, step_mels, step_mels].iter().enumerate() {
        let slice = &mel[m_off * e.mel_bins as usize..(m_off + mlen) * e.mel_bins as usize];
        m_off += mlen;
        let sub_in = pack_stream(e, slice, mlen, ci == 0, &mel_cache, &c1, &c2);
        mel_cache = sub_in.next_mel_cache.clone();
        let sout = run(&sub_g, &sub_ws, 0, &sub_tensors(&sub_in, ch, f3)).unwrap();
        let emb = sout[0].floats().unwrap().to_vec();
        c1 = sout[1].floats().unwrap().to_vec();
        c2 = sout[2].floats().unwrap().to_vec();
        st_embeds.extend_from_slice(&emb);

        let q_len = sub_in.frames;
        let k_len = cache_cap + q_len;
        let pos_len = q_len + k_len - 1;
        let ein = vec![
            Tensor::f32(vec![1, q_len, h], emb),
            Tensor::f32(vec![pos_len, h], rel_pos_embed(q_len, k_len, h)),
            Tensor::u32(
                vec![heads, 1, q_len, k_len],
                rel_shift_ids(heads, q_len, k_len),
            ),
            Tensor::f32(
                vec![1, 1, q_len, k_len],
                stream_mask(q_len, cache_cap, valid_cache),
            ),
            Tensor::f32(vec![1, q_len, 1], vec![1.0; q_len]),
            Tensor::f32(vec![1, 1, c.num_prompts as usize], oh.clone()),
            Tensor::f32(vec![layers, 1, heads, hd, cache_cap], k_cache),
            Tensor::f32(vec![layers, 1, heads, hd, cache_cap], v_cache),
            Tensor::f32(vec![layers, 1, conv_pad, h], conv_cache),
        ];
        let eout = run(&enc_g, &enc_ws, 0, &ein).unwrap();
        st_hidden.extend_from_slice(eout[0].floats().unwrap());
        st_proj.extend_from_slice(eout[1].floats().unwrap());
        k_cache = eout[2].floats().unwrap().to_vec();
        v_cache = eout[3].floats().unwrap().to_vec();
        conv_cache = eout[4].floats().unwrap().to_vec();
        valid_cache = (valid_cache + q_len).min(cache_cap);
    }
    assert!(max_abs_diff(&st_embeds, &off_embeds) < 1e-5);
    assert!(max_abs_diff(&st_hidden, &off_hidden) < 1e-4);
    assert!(max_abs_diff(&st_proj, &off_proj) < 1e-4);

    // LSTM decoder and Joint argmax reference parity.
    let dh = c.decoder_hidden as usize;
    let dl = c.decoder_layers as usize;
    let dec_ws = weights(&dec_g, &mut Noise(17));
    let jnt_ws = weights(&jnt_g, &mut Noise(19));
    let x_emb: Vec<f32> = (0..dh).map(|_| rng.draw() * 0.2).collect();
    let h_in: Vec<f32> = (0..dl * dh).map(|_| rng.draw() * 0.1).collect();
    let c_in: Vec<f32> = (0..dl * dh).map(|_| rng.draw() * 0.1).collect();
    let dout = run(
        &dec_g,
        &dec_ws,
        0,
        &[
            Tensor::f32(vec![1, dh], x_emb.clone()),
            Tensor::f32(vec![dl, 1, dh], h_in.clone()),
            Tensor::f32(vec![dl, 1, dh], c_in.clone()),
        ],
    )
    .unwrap();
    let by_name = |g: &Graph, ws: &[Tensor]| -> HashMap<String, Vec<f32>> {
        g.weights
            .iter()
            .zip(ws)
            .map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap().to_vec()))
            .collect()
    };
    let dot_rows = |w: &[f32], b: Option<&[f32]>, x: &[f32]| -> Vec<f32> {
        w.chunks_exact(x.len())
            .enumerate()
            .map(|(r, row)| {
                row.iter()
                    .zip(x)
                    .fold(b.map_or(0.0, |v| v[r]), |acc, (a, v)| acc + a * v)
            })
            .collect()
    };
    let dm = by_name(&dec_g, &dec_ws);
    let mut cur = x_emb;
    let mut h_ref = Vec::new();
    let mut c_ref = Vec::new();
    for l in 0..dl {
        let hp = &h_in[l * dh..(l + 1) * dh];
        let cp = &c_in[l * dh..(l + 1) * dh];
        let a = dot_rows(&dm[&format!("layers.{l}.ih")], None, &cur);
        let b = dot_rows(
            &dm[&format!("layers.{l}.hh")],
            Some(&dm[&format!("layers.{l}.bias")]),
            hp,
        );
        let g: Vec<f32> = a.iter().zip(&b).map(|(u, v)| u + v).collect();
        let mut hn = vec![0.0f32; dh];
        let mut cn = vec![0.0f32; dh];
        for i in 0..dh {
            let ig = 1.0 / (1.0 + (-g[i]).exp());
            let fg = 1.0 / (1.0 + (-g[dh + i]).exp());
            let gg = g[2 * dh + i].tanh();
            let og = 1.0 / (1.0 + (-g[3 * dh + i]).exp());
            cn[i] = fg * cp[i] + ig * gg;
            hn[i] = og * cn[i].tanh();
        }
        h_ref.extend_from_slice(&hn);
        c_ref.extend_from_slice(&cn);
        cur = hn;
    }
    let dec_ref = dot_rows(&dm["proj"], Some(&dm["proj_bias"]), &cur);
    assert!(max_abs_diff(dout[0].floats().unwrap(), &dec_ref) < 1e-5);
    assert!(max_abs_diff(dout[1].floats().unwrap(), &h_ref) < 1e-5);
    assert!(max_abs_diff(dout[2].floats().unwrap(), &c_ref) < 1e-5);

    let enc_row = &off_proj[..dh];
    let jout = run(
        &jnt_g,
        &jnt_ws,
        0,
        &[
            Tensor::f32(vec![1, dh], enc_row.to_vec()),
            Tensor::f32(vec![1, dh], dec_ref.clone()),
        ],
    )
    .unwrap();
    let jm = by_name(&jnt_g, &jnt_ws);
    let act: Vec<f32> = enc_row
        .iter()
        .zip(&dec_ref)
        .map(|(a, b)| (a + b).max(0.0))
        .collect();
    let logits = dot_rows(&jm["head"], Some(&jm["head_bias"]), &act);
    let want = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(jout[0].indices().unwrap(), vec![want]);
}

/// Stacks per-stream `[layers, per]` blocks into `[layers, streams, per]`.
fn stack_layers(parts: &[Vec<f32>], layers: usize) -> Vec<f32> {
    let per = parts[0].len() / layers;
    let mut out = Vec::new();
    for l in 0..layers {
        for p in parts {
            out.extend_from_slice(&p[l * per..(l + 1) * per]);
        }
    }
    out
}

/// Stream `s` of `[layers, streams, per]`.
fn unstack_layers(all: &[f32], layers: usize, streams: usize, s: usize) -> Vec<f32> {
    let per = all.len() / (layers * streams);
    (0..layers)
        .flat_map(|l| all[(l * streams + s) * per..][..per].iter().copied())
        .collect()
}

#[test]
fn batched_streams_match() {
    let mut c = Config::small();
    c.max_batch = 3;
    let e = &c.encoder;
    let enc_g = encoder_program::<Linear>(&c);
    let dec_g = decoder_program(&c);
    let jnt_g = joint_program(&c);
    let (h, layers, heads, hd) = (
        e.hidden as usize,
        e.layers as usize,
        e.heads as usize,
        e.head_dim() as usize,
    );
    let cache_cap = e.cache_cap();
    let conv_pad = (e.conv_kernel - 1) as usize;
    let (dh, dl, np) = (
        c.decoder_hidden as usize,
        c.decoder_layers as usize,
        c.num_prompts as usize,
    );
    let q_len = e.chunk_enc_frames(e.default_lookahead);
    let k_len = cache_cap + q_len;
    let pos = Tensor::f32(vec![q_len + k_len - 1, h], rel_pos_embed(q_len, k_len, h));
    let n = 3usize;
    let valid = [0, 3, cache_cap];
    let prompts = [0, 1, 2];

    let mut rng = Noise(23);
    let mut draw =
        |len: usize, scale: f32| -> Vec<f32> { (0..len).map(|_| rng.draw() * scale).collect() };
    let emb: Vec<_> = (0..n).map(|_| draw(q_len * h, 0.5)).collect();
    let kc: Vec<_> = (0..n)
        .map(|_| draw(layers * heads * hd * cache_cap, 0.3))
        .collect();
    let vc: Vec<_> = (0..n)
        .map(|_| draw(layers * heads * hd * cache_cap, 0.3))
        .collect();
    let cc: Vec<_> = (0..n).map(|_| draw(layers * conv_pad * h, 0.3)).collect();

    let enc_ws = weights(&enc_g, &mut Noise(13));
    let single = |s: usize| {
        run(
            &enc_g,
            &enc_ws,
            0,
            &[
                Tensor::f32(vec![1, q_len, h], emb[s].clone()),
                pos.clone(),
                Tensor::u32(
                    vec![heads, 1, q_len, k_len],
                    rel_shift_ids(heads, q_len, k_len),
                ),
                Tensor::f32(
                    vec![1, 1, q_len, k_len],
                    stream_mask(q_len, cache_cap, valid[s]),
                ),
                Tensor::f32(vec![1, q_len, 1], vec![1.0; q_len]),
                Tensor::f32(vec![1, 1, np], prompt_one_hot(prompts[s], np)),
                Tensor::f32(vec![layers, 1, heads, hd, cache_cap], kc[s].clone()),
                Tensor::f32(vec![layers, 1, heads, hd, cache_cap], vc[s].clone()),
                Tensor::f32(vec![layers, 1, conv_pad, h], cc[s].clone()),
            ],
        )
        .unwrap()
    };
    let masks: Vec<f32> = (0..n)
        .flat_map(|s| stream_mask(q_len, cache_cap, valid[s]))
        .collect();
    let ones: Vec<f32> = prompts
        .iter()
        .flat_map(|&p| prompt_one_hot(p, np))
        .collect();
    let batched = run(
        &enc_g,
        &enc_ws,
        0,
        &[
            Tensor::f32(vec![n, q_len, h], emb.concat()),
            pos.clone(),
            Tensor::u32(
                vec![heads, n, q_len, k_len],
                rel_shift_ids(heads * n, q_len, k_len),
            ),
            Tensor::f32(vec![n, 1, q_len, k_len], masks),
            Tensor::f32(vec![n, q_len, 1], vec![1.0; n * q_len]),
            Tensor::f32(vec![n, 1, np], ones),
            Tensor::f32(
                vec![layers, n, heads, hd, cache_cap],
                stack_layers(&kc, layers),
            ),
            Tensor::f32(
                vec![layers, n, heads, hd, cache_cap],
                stack_layers(&vc, layers),
            ),
            Tensor::f32(vec![layers, n, conv_pad, h], stack_layers(&cc, layers)),
        ],
    )
    .unwrap();
    let f = |t: &Tensor| t.floats().unwrap().to_vec();
    let (bh, bp) = (f(&batched[0]), f(&batched[1]));
    for s in 0..n {
        let one = single(s);
        assert!(max_abs_diff(&bh[s * q_len * h..][..q_len * h], &f(&one[0])) < 1e-5);
        assert!(max_abs_diff(&bp[s * q_len * dh..][..q_len * dh], &f(&one[1])) < 1e-5);
        for out in 2..5 {
            let got = unstack_layers(&f(&batched[out]), layers, n, s);
            assert!(
                max_abs_diff(&got, &f(&one[out])) < 1e-5,
                "stream {s} out {out}"
            );
        }
    }

    // Batched predictor step and joint argmax.
    let dec_ws = weights(&dec_g, &mut Noise(17));
    let jnt_ws = weights(&jnt_g, &mut Noise(19));
    let x: Vec<_> = (0..n).map(|_| draw(dh, 0.2)).collect();
    let hs: Vec<_> = (0..n).map(|_| draw(dl * dh, 0.1)).collect();
    let cs: Vec<_> = (0..n).map(|_| draw(dl * dh, 0.1)).collect();
    let dec = |rows: usize, x: Vec<f32>, hs: Vec<f32>, cs: Vec<f32>| {
        run(
            &dec_g,
            &dec_ws,
            0,
            &[
                Tensor::f32(vec![rows, dh], x),
                Tensor::f32(vec![dl, rows, dh], hs),
                Tensor::f32(vec![dl, rows, dh], cs),
            ],
        )
        .unwrap()
    };
    let bd = dec(n, x.concat(), stack_layers(&hs, dl), stack_layers(&cs, dl));
    let mut outs = Vec::new();
    for s in 0..n {
        let one = dec(1, x[s].clone(), hs[s].clone(), cs[s].clone());
        assert!(max_abs_diff(&f(&bd[0])[s * dh..][..dh], &f(&one[0])) < 1e-5);
        assert!(max_abs_diff(&unstack_layers(&f(&bd[1]), dl, n, s), &f(&one[1])) < 1e-5);
        assert!(max_abs_diff(&unstack_layers(&f(&bd[2]), dl, n, s), &f(&one[2])) < 1e-5);
        outs.push(f(&one[0]));
    }
    let frames: Vec<_> = (0..n).map(|_| draw(dh, 0.4)).collect();
    let joint = |rows: usize, enc: Vec<f32>, dec: Vec<f32>| {
        run(
            &jnt_g,
            &jnt_ws,
            0,
            &[
                Tensor::f32(vec![rows, dh], enc),
                Tensor::f32(vec![rows, dh], dec),
            ],
        )
        .unwrap()[0]
            .indices()
            .unwrap()
            .to_vec()
    };
    let want: Vec<_> = (0..n)
        .flat_map(|s| joint(1, frames[s].clone(), outs[s].clone()))
        .collect();
    assert_eq!(joint(n, frames.concat(), outs.concat()), want);
}
