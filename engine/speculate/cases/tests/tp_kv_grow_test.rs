//! 2-rank collective speculative KV growth tests.
use tessera_speculate_cases::testing::{
    tp_dfly_edge, tp_kv_grow, tp_kv_proto, tp_rank_abort, tp_solo_edge,
};
macro_rules! kv_cases {
    ($($m:ident => [$($n:ident),* $(,)?]);* $(;)?) => {
        $($(#[test] fn $n() { $m::$n(); })*)*
    };
}
kv_cases! {
    tp_kv_grow => [
        tp_dflash_collective_grow, tp_busy_cap_active, tp_short_then_long,
        tp_mtp_collective_grow, tp_mtp_target_oom, tp_dfly_collective_grow,
        dfly_capped_target_open, dual_open_rejects_tiered, tp_open_asym_err,
    ];
    tp_kv_proto => [
        tp_mixed_layout, tp_peer_rollback, tp_rollback_inconsistent, tp_peer_min_shrink,
        tp_open_pool_mismatch, tp_open_tier_mismatch, tp_unranked_required_cap,
        tp_dflash_spec_boundary, tp_dual_selector_slots, tp_dfly_reuse_mismatch,
        tp_dfly_visual_replay, tp_mtp_paused_headroom,
    ];
    tp_dfly_edge => [
        dfly_capped_fits_final, dfly_peer_larger_context, dfly_batch_chunks_ctx,
        dfly_chunk_feed_tail, dflash_rejects_shared, tp_prep_vote_paths, solo_rejects_shared,
        tp_overlap_and_layout, tp_open_early_err, solo_mtp_prompt_cap, tp_submit_fail_sync,
        tp_dfly_solo_visual, solo_target_tiered, tp_solo_cfg_agree, tp_solo_preflight,
    ];
    tp_solo_edge => [
        dfly_dense_target_peer, unranked_defer_mid_grow, tp_local_drafter_mismatch,
        tp_solo_asym_tiered, tp_dual_mode_tokens, tp_solo_large_chunk, tp_local_ttt_mismatch,
        tp_local_mtp_mismatch, tp_solo_bad_taps, tp_solo_bad_markers, tp_local_dflash_overbudget,
        tp_solo_vocab_mismatch, tp_local_proposal_diverge, tp_solo_oob_knobs,
        tp_solo_anchor_diverge, tp_batch_vocab_mismatch, tp_tree_missing_role,
        tp_tree_unsynced_lead, tp_tree_width_mismatch, tp_dflash_anchor_diverge,
        tp_tree_ple_port, tp_slot_split_diverge, tp_sliced_ple_port,
    ];
    tp_rank_abort => [
        tp_drafter_sums_first, tp_agree_bytes_fit, tp_dfly_short_ids,
        tp_batch_d2t_cap, tp_ctrl_abort_edges,
    ];
}
#[test]
fn disk_msg_codec() {
    // Disk codec rejects trailing bytes and Head::Edited prefixes.
    let keys = tessera_kv::page_keys([7, 9], &[1, 2, 3, 4], 4);
    let mut frame = tessera_kv::DiskMsg::Prefix(keys.clone()).encode();
    assert!(
        matches!(tessera_kv::decode_msg(&frame), Some(tessera_kv::DiskMsg::Prefix(k)) if k == keys)
    );
    frame.push(0);
    assert!(tessera_kv::decode_msg(&frame).is_none());
    let edited: Vec<u8> = [3u32, 1, 1, 0, 0, 0, 3, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(tessera_kv::decode_msg(&edited).is_none());
}
