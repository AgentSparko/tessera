use crate::names::{attach_mixed, resolve, rules};
use crate::testing::{ScaledOffer, claims, offered, tensor_name};
use tessera_checkpoint::Slice;
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::keys::Unresolved;
use tessera_engine::shared::Swiglu;
use tessera_engine::{Graph, Norm, PathSeg, Pins};

/// The toy decoder, with its own head.
fn graph() -> Graph {
    let mut c = Config::toy(1, 8);
    c.tied = false;
    stepper::<Norm, Swiglu>(&c)
}

#[test]
fn both_spellings_resolve() {
    let g = graph();
    for gguf in [false, true] {
        let slices = offered(&g, gguf);
        let names: Vec<String> = resolve(&g, &slices, &[])
            .unwrap()
            .into_iter()
            .map(|c| c.name)
            .collect();
        let want: Vec<String> = slices.iter().map(|s| s.name.clone()).collect();
        assert_eq!(names, want);
    }
    let mut conv = offered(&g, false);
    let q = conv
        .iter_mut()
        .find(|s| s.name.contains("0.self_attn.q_proj"))
        .unwrap();
    q.shape = vec![q.shape[0], 2, q.shape[1] / 2];
    assert!(resolve(&g, &conv, &[]).is_ok());
}

#[test]
fn refuses_doubt() {
    let g = graph();
    let mut slices = offered(&g, false);
    let q = slices
        .iter()
        .find(|s| s.name.contains("0.self_attn.q_proj"))
        .unwrap();
    let extra = Slice {
        name: "model.layers.0.self_attn.q.weight".into(),
        ..q.clone()
    };
    slices.push(extra);
    slices.retain(|s| s.name != "model.norm.weight");
    let down = slices
        .iter_mut()
        .find(|s| s.name.contains("0.mlp.down"))
        .unwrap();
    down.shape.reverse();
    let Err(Unresolved {
        missing, ambiguous, ..
    }) = resolve(&g, &slices, &[])
    else {
        panic!("doubt refused");
    };
    assert_eq!(missing, ["layers.0.mlp.down", "norm"]);
    assert_eq!(ambiguous.len(), 1);
    assert!(ambiguous[0].0.ends_with(".q") && ambiguous[0].1.len() == 2);
    // Singleton-axis alias makes embed ambiguous like device resolve.
    let mut emb = offered(&g, false);
    let mut dup = emb[0].clone();
    let want = [dup.shape[0], dup.shape[1]];
    assert!(crate::names::embed_slice(&emb, &[], want).is_some());
    (dup.name, dup.shape) = ("wte.weight".into(), vec![want[0], 1, want[1]]);
    emb.push(dup);
    assert!(
        crate::names::embed_slice(&emb, &[], want).is_none() && resolve(&g, &emb, &[]).is_err()
    );
}

#[test]
fn rules_decide() {
    let g = graph();
    let mut slices = offered(&g, false);
    slices
        .iter_mut()
        .for_each(|s| s.name = s.name.replace("q_proj", "query"));
    assert!(resolve(&g, &slices, &[]).is_err());
    let repo = rules(r#"{"layers.*.q": "model.layers.*.self_attn.query"}"#).unwrap();
    let names = resolve(&g, &slices, &[&repo]).unwrap();
    let q = "model.layers.0.self_attn.q_proj.weight";
    let at = g
        .weights
        .iter()
        .position(|w| tensor_name(&w.path, false).unwrap() == q);
    assert_eq!(
        names[at.unwrap()].name,
        "model.layers.0.self_attn.query.weight"
    );
    let user = rules(r#"{"layers.*.q": "elsewhere.*"}"#).unwrap();
    let failed = resolve(&g, &slices, &[&repo, &user]).unwrap_err();
    assert_eq!(failed.missing, ["layers.0.q", "layers.1.q"]);
    let text = failed.to_string();
    assert!(
        text.contains("layers.0.q (expected elsewhere.0): in no slice"),
        "{text}"
    );
    let wrapped = crate::names::context(
        Box::new(failed),
        "MTP layer 78",
        Some("drop --mtp to serve the target model alone."),
    );
    let shown = wrapped.to_string();
    assert!(shown.contains("MTP layer 78:"), "{shown}");
    assert!(shown.contains("hint: drop --mtp"), "{shown}");
    let wrong = rules(r#"{"norm": "model.layers.0.self_attn.query"}"#).unwrap();
    let failed = resolve(&g, &slices, &[&repo, &wrong]).unwrap_err();
    assert!(
        failed
            .to_string()
            .contains("norm: model.layers.0.self_attn.query.weight")
    );
}

#[test]
fn combine_align_safe() {
    let c = crate::names::combine_align;
    assert_eq!(c([0, 128], [2, 4]), [0, 128]);
    assert_eq!(c([usize::MAX, 1], [2, 1]), [0, 1]);
}
#[test]
fn attach_mixed_scales() {
    let g = graph();
    let o = ScaledOffer::named(vec![], &[("a", 0.5), ("b", 0.5), ("c", 0.25)]);
    let c = claims("a", &[&[], &["a", "b"], &["a", "c"], &["a", "d"]]);
    let p = attach_mixed(Pins::default(), &g, &o, &c);
    let k = |i: usize| PathSeg::dotted(&g.weights[i].path);
    let got: Vec<_> = (0..4).map(|i| p.input_scales.get(&k(i)).copied()).collect();
    assert_eq!(got, [Some(0.5), Some(0.5), None, None]);
}
