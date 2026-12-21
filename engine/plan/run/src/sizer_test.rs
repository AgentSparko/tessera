use crate::sizer;
use crate::testing::host;
use std::marker::PhantomData;
use tessera_engine_settings::Memory::Device;
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_lower::{KeptInfo, Plan, Slot};

/// A plan of `buffers` with no steps.
fn bare(buffers: Vec<usize>) -> Plan {
    let zones = vec![0; buffers.len()];
    Plan {
        id: Plan::fresh(),
        zones,
        buffers,
        ..Plan::default()
    }
}

#[test]
fn sizer_stage_fits_reserve() {
    let mut pl = tessera_gpukit::Platform::preset("cuda", "sm_121").unwrap();
    let a = 1u64 << 30;
    (pl.memory, pl.integrated) = (1u64 << 60, true);
    let mut r = crate::sizer::passive(&Plan::default(), pl.clone(), "test", |_| {});
    let bm = r.base_mut();
    (bm.budget, bm.device_memory) = (crate::run::Base::new(Device, &pl).budget, true);
    bm.record_reserve(a, a / 2, 0, a);
    let sf = |x, av| crate::sizer::stage_fits_at(r.as_ref(), (x, 0), [0; 5], ((a, 0), av));
    assert!(sf(a / 4, Some(a)) == Some(a / 4 + a / 2) && sf(a * 3 / 5, Some(a)).is_none());
    assert!(sf(1, Some(0)).is_none() && sf(a, None) == Some(0));
}

#[test]
fn sizer_guard_order() {
    trait NotSend {
        const IS_SEND: bool = false;
    }
    struct Check<T: ?Sized>(PhantomData<T>);
    impl<T: ?Sized> NotSend for Check<T> {}
    impl<T: Send + ?Sized> Check<T> {
        const IS_SEND: bool = true;
    }
    const { assert!(!Check::<sizer::SizerGuard>::IS_SEND && Check::<sizer::Scope>::IS_SEND) };
    // Out-of-order drop: dropping outer never clobbers or resurrects.
    let (outer, inner) = (sizer::sizing(), sizer::sizing());
    assert!(crate::open(bare(vec![2048]), &host()).is_ok());
    assert!(inner.sized().scratch >= 2048 && outer.sized().scratch == 0);
    drop(outer);
    assert!(sizer::counting() && crate::open(bare(vec![4096]), &host()).is_ok());
    assert!(inner.sized().scratch >= 4096);
    drop(inner);
    assert!(!sizer::counting());
}

/// Dry-run sizing counts the state stage on GPUs only.
#[test]
fn sizer_stage_gpu_only() {
    let kept = |s: &Settings| {
        let mut plan = bare(vec![256, 512]);
        plan.kept = vec![(0, Slot::floats(1, 128))];
        plan.kept_info = vec![KeptInfo {
            slots: 2,
            context: 1,
            width: 64,
            page_rows: 0,
            interleaved: false,
            sparse: false,
            replicated: false,
        }];
        let g = sizer::sizing();
        assert!(crate::open(plan, s).is_ok());
        g.sized().kept
    };
    let mut gpu = host();
    gpu.backend = Pick::Gpu(Backend::Cuda);
    assert_eq!(kept(&gpu), kept(&host()) + 256);
}
