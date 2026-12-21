//! Graph construction regressions for released Ling-3.2 Bailing configs.

use tessera_graph::{EntryKind, Role, verify};
use tessera_models_moe::bailing::{self, Config, Mixing, RotatedMoe};

#[test]
fn ling32_flash_stepper() {
    let mut cfg = Config::ling32_flash(1, 4096);
    assert_eq!(cfg.layers.iter().filter(|&&k| k == Mixing::Kda).count(), 63);
    assert_eq!(cfg.layers.iter().filter(|&&k| k == Mixing::Mla).count(), 9);
    // Plain stepper traces 63 KDA and 9 MLA layers.
    cfg.base.tree_verify = false;
    let plain = bailing::stepper::<RotatedMoe>(&cfg);
    verify(&plain).unwrap();
    assert!(!plain.entries.iter().any(|e| {
        e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == Role::TreeMeta)
    }));

    // Tree-verify stepper must trace and verify with taps enabled.
    cfg.base.stack.taps = vec![12, 24, 36, 48, 60];
    cfg.base.tree_verify = true;
    let tree = bailing::stepper::<RotatedMoe>(&cfg);
    verify(&tree).unwrap();
    let has = |role: Role| {
        tree.entries
            .iter()
            .any(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == role))
    };
    assert!(has(Role::TreeMeta) && has(Role::TreeParents) && has(Role::CompactSrc));
}
