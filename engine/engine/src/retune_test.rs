use crate::testing::{gen_ids, open_engine, req, toy_decoder};
use tessera_lower::{Launching, Recipe};

#[test]
fn retune_matches_fresh() {
    let mut next = Recipe {
        barred: vec!["lanes".into()],
        launch: Launching {
            graphs: false,
            pdl: false,
        },
        ..Recipe::default()
    };
    next.shape.parse("tiled:band=4").unwrap();
    let (graph, w) = toy_decoder(2, 16, 41);
    for settings in tessera_run_device::testing::runs() {
        let mut engine = open_engine(&graph, &w, 16, &Recipe::default(), &settings);
        let _ = gen_ids(&mut engine, req(&[3, 9, 4, 2], 4));
        assert!(engine.retune(&next).unwrap());
        assert!(!engine.kernels().contains_key("lanes"));
        for prompt in [&[1, 5, 2][..], &[7, 3, 8, 4, 6]] {
            let mut fresh = open_engine(&graph, &w, 16, &next, &settings);
            assert_eq!(
                gen_ids(&mut engine, req(prompt, 5)),
                gen_ids(&mut fresh, req(prompt, 5))
            );
        }
    }
}
