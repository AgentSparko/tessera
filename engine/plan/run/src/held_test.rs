use crate::held::{Held, scratch_size};
use crate::slice_test::sizing;
use crate::testing::loaded;
use tessera_lower::{Plan, Slot};
use tessera_mem::{Buffer, Host};

#[test]
fn scratch_rounds_in_steps() {
    assert_eq!(scratch_size(1 << 20), 1 << 20);
    assert_eq!(scratch_size(256 << 20), 256 << 20);
    assert_eq!(scratch_size((256 << 20) + 1), 320 << 20);
    assert_eq!(
        scratch_size((4 << 30) + (300 << 20)),
        (4 << 30) + (320 << 20)
    );
}

/// Binds `plan` to host buffers.
fn bind_host(held: &mut Held, plan: &Plan, retired: &mut Vec<Buffer>) {
    let alloc = |z, b, _| Ok(Buffer::new(z, Host::new(b)));
    held.bind_sized(plan, |_, _| None, retired, alloc).unwrap();
}

/// A plan of one scratch buffer of `bytes`.
fn scratch_plan(bytes: usize) -> Plan {
    Plan {
        buffers: vec![bytes],
        ..Plan::default()
    }
}

#[test]
#[should_panic(expected = "upload_at past slot")]
fn upload_at_oob_panics() {
    let mut held = Held::default();
    bind_host(&mut held, &scratch_plan(256), &mut Vec::new());
    let _ = held.upload_at(Slot::floats(0, 8), 8, &[0u8; 64]);
}

#[test]
#[should_panic(expected = "upload_held past buffer")]
fn upload_held_oob_panics() {
    let mut held = Held::default();
    let mut plan = Plan {
        buffers: vec![64],
        weights: vec![loaded(7, Slot::floats(0, 64))],
        ..Plan::default()
    };
    plan.weights[0].slot.offset = 128;
    bind_host(&mut held, &plan, &mut Vec::new());
    let _ = held.upload_held(7, None, 256, &vec![0u8; 256]);
}

#[test]
fn drop_scratch_before_grow() {
    let mut held = Held::default();
    let small = scratch_plan(1 << 20);
    let mut retired = Vec::new();
    bind_host(&mut held, &small, &mut retired);
    assert!(!held.grows_large_scratch(&small));

    let big = scratch_plan(512 << 20);
    assert!(held.grows_large_scratch(&big));
    held.drop_scratch(&mut retired);
    assert_eq!(retired.len(), 1);
    assert!(!held.grows_large_scratch(&big));
}

#[test]
fn release_subset_weights() {
    use crate::sizer::stage_plan_delta;

    let wt = |weight, buffer, offset, len| {
        loaded(
            weight,
            Slot {
                offset,
                ..Slot::floats(buffer, len)
            },
        )
    };
    let base = Plan {
        buffers: vec![4096, 8192],
        zones: vec![0, 0],
        weights: vec![wt(0, 0, 0, 1024), wt(1, 1, 0, 2048)],
        ..Plan::default()
    };
    // Owned plan expands buffer 0 with extra weight 2.
    let owned = Plan {
        buffers: vec![12288, 8192],
        zones: vec![0, 0],
        weights: vec![wt(0, 0, 0, 1024), wt(2, 0, 4096, 2048), wt(1, 1, 0, 2048)],
        ..Plan::default()
    };
    let mut held = Held::default();
    let mut retired = Vec::new();
    bind_host(&mut held, &base, &mut retired);
    assert_eq!(held.total(), 4096 + 8192);
    assert_eq!(held.stage_delta(&owned), 8192);
    assert_eq!(stage_plan_delta(&base, &owned), 8192);

    // Unloaded subset arena 0 retires before allocating 12288.
    held.release_subset_weights(&owned, &mut retired);
    assert_eq!(retired.len(), 1);
    assert_eq!(retired[0].bytes(), 4096);
    assert_eq!(held.total(), 8192);

    held.stage_weights(&owned, |z, bytes, _| Ok(Buffer::new(z, Host::new(bytes))))
        .unwrap();
    assert_eq!(held.total(), 12288 + 8192);

    // Once loaded, release_subset_weights leaves live buffers untouched.
    held.mark_weights_loaded();
    let bigger = Plan {
        buffers: vec![16384, 8192],
        zones: vec![0, 0],
        weights: vec![
            wt(0, 0, 0, 1024),
            wt(2, 0, 4096, 2048),
            wt(3, 0, 12288, 1024),
            wt(1, 1, 0, 2048),
        ],
        ..Plan::default()
    };
    assert_eq!(held.stage_delta(&bigger), 16384);
    retired.clear();
    held.release_subset_weights(&bigger, &mut retired);
    assert!(retired.is_empty());

    // Direct upload preserves bytes and OverBudget keeps bindings intact.
    let s = tessera_lower::Settings {
        backend: tessera_lower::Pick::Host,
        ..Default::default()
    };
    let mut runner = crate::open(base.clone(), &s).unwrap();
    let raw = vec![0x4bu8; 4096];
    runner
        .held_mut()
        .mapped_slot(Slot::floats(0, 1024))
        .unwrap()
        .copy_from_slice(&raw);
    runner.stage_weights(&owned).unwrap();
    assert_eq!(runner.held().bytes(Slot::floats(0, 1024)).unwrap(), raw);
    runner.drop_extra_weights(&base).unwrap();
    assert_eq!(runner.held().bytes(Slot::floats(0, 1024)).unwrap(), raw);
    assert_eq!(runner.held().total(), 4096 + 8192);
    drop(runner);

    let tight = tessera_lower::Settings {
        memory: tessera_engine_settings::Memory::Bytes(12288),
        ..s
    };
    let mut tight_runner = crate::open(base, &tight).unwrap();
    assert!(tight_runner.stage_weights(&owned).is_err());
    let kept = tight_runner.held().bytes(Slot::floats(0, 1024)).unwrap();
    assert_eq!(kept.len(), 4096);
}

#[test]
fn stage_var_disjoint() {
    let ec = tessera_lower::form::named("ec_mxfp8").unwrap();
    let mut comp = tessera_lower::Slot::floats(0, 64 * 512);
    (comp.form, comp.dims, comp.shape) = (ec, 2, [64, 512, 0, 0]);
    let mut plain = tessera_lower::Slot::floats(0, 4);
    plain.offset = comp.bytes().next_multiple_of(256);
    let mixed = Plan {
        weights: vec![loaded(0, comp), loaded(1, plain)],
        buffers: vec![plain.offset + 256],
        ..Plan::default()
    };
    let mut held = Held::default();
    let alloc = |z, b, _| Ok(Buffer::new(z, Host::new(b)));
    held.stage_weights(&mixed, alloc).unwrap();
    let split = held.split_var_weights(&mixed, false);
    let reuse = held.reuse_weights(split.as_ref(), |_, _| None).into_owned();
    held.bind(&reuse, alloc).unwrap();
    let [sa, sb] = [reuse.weights[0].slot, reuse.weights[1].slot];
    assert_ne!(
        held.bound_indices()[sa.buffer as usize],
        held.bound_indices()[sb.buffer as usize]
    );
    let small = tessera_mem::ec_mxfp8::pack_matrix(&vec![1.0; 64 * 512], 64, 512);
    let buf = Buffer::new(0, Host::new(small.len()));
    held.replace_var_weight(0, sa, buf, &small).unwrap();
    assert_eq!(held.span(sa), small.len());
    held.upload(sb, &[0u8; 16]).unwrap();

    // Staged whole weight must not overwrite active shard.
    let mut whole = tessera_lower::Slot::floats(0, 128 * 512);
    (whole.form, whole.dims, whole.shape) = (ec, 2, [128, 512, 0, 0]);
    let extra = Plan {
        weights: vec![loaded(0, whole)],

        buffers: vec![whole.bytes()],
        ..Plan::default()
    };
    held.stage_weights(&extra, alloc).unwrap();
    let big = tessera_mem::ec_mxfp8::pack_matrix(&vec![2.0; 128 * 512], 128, 512);
    held.replace_var_places(0, whole.bytes(), &big, |z, n| {
        Ok(Buffer::new(z, Host::new(n)))
    })
    .unwrap();
    assert_eq!(held.bytes(sa).unwrap(), small);
}

#[test]
fn sizer_scoped_thread() {
    use crate::sizer::{Scopes, counting};
    let elsewhere = |s: Scopes| std::thread::spawn(move || s.run(counting)).join().unwrap();
    assert!(!elsewhere(Scopes::current()));
    let _g = crate::sizer::sizing();
    assert!(elsewhere(Scopes::current()));
}

#[test]
fn passive_sizing_io() {
    let slot = tessera_lower::Slot::floats(1, 4);
    let plan = Plan {
        inputs: vec![slot],
        buffers: vec![16, 16],
        ..Plan::default()
    };
    let _g = crate::sizer::sizing();
    let mut run = crate::sizer::Sizer::open(&plan, &tessera_engine_settings::Settings::default())
        .expect("sizing runner");
    assert!(run.upload_weight(0, slot, &[0u8; 16]).is_ok());
    assert!(
        run.upload_held_weight(0, None, slot, 16, &[0u8; 16])
            .is_ok()
    );
    assert!(run.load_packed(0, &[0u8; 16]).is_ok());
    let input = tessera_lower::Tensor::f32(vec![4], vec![0.0; 4]);
    assert!(sizing(run.write(slot, input.view())));
    assert!(sizing(run.feed(&[input.view()])));
    assert!(sizing(run.read(slot)) && sizing(run.ids(slot)));
}

#[test]
fn plan_parts_splits_aux() {
    use tessera_lower::Slot;
    let plan = Plan {
        buffers: vec![1 << 20, 4096, 12, 64, 128],
        kept: vec![(0, Slot::floats(0, 1 << 18))],
        table: Some(Slot::floats(1, 1024)),
        counters: Some(Slot::floats(2, 3)),
        inputs: vec![Slot::floats(3, 16)],
        ..Plan::default()
    };
    let p = crate::sizer::plan_parts(&plan);
    assert_eq!((p[0], p[1], p[2], p[3]), (0, 1 << 20, 4096, 16));
    assert!(p[4] >= 64 && p[5] >= 128);
}

#[test]
fn sizer_tracks_ple() {
    let (plan, cfg) = (scratch_plan(128), Default::default());
    let guard = crate::sizer::sizing();
    let _r = crate::sizer::Sizer::open(&plan, &cfg).expect("sizing runner");
    let (g0, g1) = (crate::sizer::track_ple(1024), crate::sizer::track_ple(2048));
    assert_eq!(guard.sized().ple, 3072);
    drop((g0, g1));
    let _g2 = crate::sizer::track_ple(1536);
    assert_eq!(guard.sized().ple, 3072);
}

#[test]
fn shared_budget_ledger() {
    use crate::Error::OverBudget;
    use tessera_engine_settings::{Memory, Pick, Settings};

    // Cloned settings share live budget, rollback, and Drop release.
    let plat = tessera_gpukit::Platform::default();
    let shared = Settings {
        memory: Memory::Bytes(12288),
        ..Default::default()
    };
    let mut b1 = crate::run::Base::for_settings(&shared, &plat);
    b1.adopt(&scratch_plan(8192));
    b1.sync_ledger(0);
    b1.try_reserve(12288).unwrap();
    b1.sync_ledger(0);
    assert_eq!(b1.reserved_bytes(), 8192);
    let b2 = crate::run::Base::for_settings(&shared.clone(), &plat);
    assert!(b2.try_reserve(4096).is_ok());
    assert!(matches!(
        b2.try_reserve(8192),
        Err(OverBudget {
            planned: 16384,
            budget: 12288
        })
    ));
    let dev1 = Settings {
        device: Some(1),
        ..shared.clone()
    };
    let fresh = Settings {
        memory: Memory::Bytes(12288),
        ..Default::default()
    };
    assert!(
        crate::run::Base::for_settings(&dev1, &plat)
            .try_reserve(8192)
            .is_err()
    );
    assert!(
        crate::run::Base::for_settings(&fresh, &plat)
            .try_reserve(8192)
            .is_ok()
    );
    drop(b1);
    assert!(b2.try_reserve(8192).is_ok());
    drop(b2);

    // Passive sizer reserves zero live budget while alive.
    let cfg = Settings {
        backend: Pick::Cpu,
        memory: Memory::Off,
        ..Default::default()
    };
    let mut r1 = crate::open(scratch_plan(8192), &cfg).unwrap();
    let _g = crate::sizer::sizing();
    let passive = crate::open(scratch_plan(32768), &cfg).unwrap();
    drop(_g);
    r1.replan(&scratch_plan(4096)).unwrap();
    assert_eq!(r1.base().reserved_bytes(), 8192);
    assert_eq!(passive.base().reserved_bytes(), 0);
    drop(passive);
}
