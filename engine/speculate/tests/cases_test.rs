//! The JSON speculative decoding cases, one test per case.

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases");

macro_rules! cases {
    ($($file:ident: [$($(#[$meta:meta])* $case:ident),* $(,)?]),* $(,)?) => {
        $(
            mod $file {
                $(
                    #[test]
                    $(#[$meta])*
                    fn $case() {
                        let file = stringify!($file);
                        tessera_speculate_cases::testing::run_named(super::DIR, file, stringify!($case));
                    }
                )*
            }
        )*

        #[test]
        fn cases_listed() {
            let mut listed = vec![$(
                (stringify!($file).to_string(), vec![$(stringify!($case).to_string()),*]),
            )*];
            listed.sort();
            assert_eq!(tessera_speculate_cases::testing::listing(DIR), listed);
        }
    };
}

cases!(
    adaptive_and_dual_greedy: [dflash_fixed, dflash_adaptive, mtp_adaptive, dual],
    batch_dflash_matches_single: [apart, paged16],
    batch_dflash_reuses_prefix: [apart, paged16, ranked],
    batch_dflash_rolls_window: [short_drafter],
    batch_dflash_tp: [adaptive],
    batch_dual_headless: [headless],
    batch_dual_matches_target: [one_dflash_slot, two_dflash_slots],
    batch_mtp_matches_target: [four_prompts, ling],
    batch_mtp_paged: [apart, reused],
    batch_mtp_paged_ranked: [reused],
    batch_mtp_ranked: [follower_knobs],
    dflash_matches_greedy: [plain, chunked, reused],
    dflash_tp_pairs: [toy, dflash2, kfly, dspark],
    dflash_variants: [mla_zeroed, dflash2_mla, kfly, dspark, dspark_kimi],
    dual_tp_matches_baseline: [dual_tp],
    guided_mtp_matches: [guides, guides_tied],
    keep_history: [mtp, dflash, mtp_apart, dual_solo, dual_batch],
    mtp_matches_greedy: [plain, plain_chunked, indexed, zeroed, zeroed_chunked],
    mtp_tp_pairs: [dense_tp, moe_tp, ling],
    sampled_batch_matches_plain: [batch_card, batch_control, qwen4_moe, batch_unpacked],
    sampled_matches_plain: [solo_card, solo_cool, solo_chunked, solo_control, cold, cold_control],
    solo_mtp_paged: [paged],
    stateful_batch_dflash: [three, three_paged16],
    stateful_qwen4: [dflash_reused, dflash_reused_full, dflash_guided, mtp_moe, mtp_moe_batch, mtp_dense, mtp_dense_batch],
    taps_before_final_layer: [four_layers],
);
