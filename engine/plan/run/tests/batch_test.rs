use std::sync::Arc;
use tessera_graph::DimName;
use tessera_lower::cache_test::scale_add_device;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::{Cache, Wants};
use tessera_run::{PlanSpec, wanting_batch};
use tessera_testkit::graphs::scale_add_chain;

#[test]
fn batch_matches_serial() {
    let g = scale_add_chain(3);
    let dev = scale_add_device();
    let spec = |r| PlanSpec {
        graph: &g,
        entry: 0,
        wants: Wants::ALL,
        sizes: vec![(DimName::Rows, r)],
        upto: &[],
    };
    let specs = [spec(1), spec(2), spec(4), spec(2)];
    let (mut par, mut seq) = (Cache::default(), Cache::default());
    let got: Vec<_> = wanting_batch(&mut par, &specs, &dev)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert!(Arc::ptr_eq(&got[1], &got[3]));
    for (p, s) in got.iter().zip(&specs) {
        let (exp, _) = seq
            .wanting_shared(&g, 0, s.wants, &s.sizes, s.upto, &dev)
            .unwrap();
        assert_eq!(
            (p.steps.len(), p.scratch()),
            (exp.steps.len(), exp.scratch())
        );
    }
    let hit = wanting_batch(&mut par, &[spec(2)], &dev)[0]
        .as_ref()
        .unwrap()
        .clone();
    assert!(Arc::ptr_eq(&hit, &got[1]));
}

#[test]
fn source_key_cache() {
    use std::any::TypeId;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tessera_lower::{
        Arg, Extent, Kernel, KernelRef, Launch, Shape as LShape, Slot, Source, SourceKey, Step,
        kernel_identity, kernels::Join, source_key,
    };

    #[derive(Debug)]
    struct Keyed<const TAG: u8>(u32, Arc<AtomicUsize>);
    impl<const TAG: u8> Kernel for Keyed<TAG> {
        fn name(&self) -> &'static str {
            "keyed"
        }
        fn source(&self) -> Source {
            self.1.fetch_add(1, Ordering::Relaxed);
            let Source::Made(mut body) = Map::plain(Vec::new()).source() else {
                unreachable!()
            };
            body.entry = format!("plan_{TAG}_{}", self.0);
            Source::Made(body)
        }
        fn source_key(&self) -> Option<SourceKey> {
            Some(source_key(self.0))
        }
        fn launches(&self, _: &Step) -> Vec<Launch> {
            Vec::new()
        }
    }

    let (ca, cb) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let k1 = KernelRef::new(Keyed::<0>(7, Arc::clone(&ca)));
    let k2 = KernelRef::new(Keyed::<0>(7, Arc::clone(&ca)));
    let k3 = KernelRef::new(Keyed::<0>(8, Arc::clone(&ca)));
    let kb = KernelRef::new(Keyed::<1>(7, Arc::clone(&cb)));
    assert!(k1.identity() == k2.identity() && ca.load(Ordering::Relaxed) == 1);
    assert!(k1.identity() != k3.identity() && ca.load(Ordering::Relaxed) == 2);
    assert!(k1.identity() != kb.identity() && cb.load(Ordering::Relaxed) == 1);
    assert!(k1.identity() == kernel_identity(&*k1) && kb.identity() == kernel_identity(&*kb));

    let slot = Slot::floats(0, 16);
    let step = tessera_run::testing::step(k1, vec![slot], slot);
    let body = || {
        let Source::Made(b) = Map::plain(Vec::new()).source() else {
            unreachable!()
        };
        b
    };
    let (sc, sh) = (|_: &str| Arg::count(16), LShape::Line(16));
    let exp = Launch::of(&body(), &step, false, &sc, sh);
    let builds = AtomicUsize::new(0);
    let mk = || {
        Launch::of_cached(
            TypeId::of::<Keyed<0>>(),
            Some(source_key(("lt", 1u32))),
            || {
                builds.fetch_add(1, Ordering::Relaxed);
                body()
            },
            &step,
            false,
            &sc,
            sh,
        )
    };
    assert!(mk() == exp && mk() == exp && builds.load(Ordering::Relaxed) == 1);

    let (f32_f, bf16_f) = (
        tessera_lower::form::F32_FORM,
        tessera_lower::form::BF16_FORM,
    );
    let ks = [
        KernelRef::new(Map::plain(vec![MapStage::Scale(2.0)])),
        KernelRef::new(Map::plain(vec![MapStage::Scale(3.0)])),
        KernelRef::new(Join {
            left: 8,
            right: 8,
            rows: Extent::Fixed(4),
            a_form: f32_f,
            b_form: bf16_f,
            out_form: bf16_f,
        }),
        KernelRef::new(Join {
            left: 6,
            right: 6,
            rows: Extent::Fixed(4),
            a_form: f32_f,
            b_form: bf16_f,
            out_form: bf16_f,
        }),
    ];
    for k in &ks {
        assert!(k.source_key().is_some() && k.identity() == kernel_identity(&**k));
    }
    assert!(ks[0].identity() != ks[1].identity() && ks[2].identity() != ks[3].identity());
}
