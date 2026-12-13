//! Integration test for `--kv-store` host-RAM and SSD KV caching.
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::decoder::stepper;
use tessera_engine::kv::{Keep, KvConfig, StoreKind, TierSpec};
use tessera_engine::shared::Swiglu;
use tessera_engine::testing::{
    batch_events, collect_ids, float_weights, gen_ids, host_settings, loopback_links, req,
};
use tessera_engine::{Batch, Engine, Event, Fair, Norm, Place, Recipe};
use tessera_models::decoder;
use tessera_serve::start::Options;
fn open_disk_eng(links: Option<[Sockets; 2]>, recipe: &Recipe) -> Engine {
    let settings = host_settings();
    let g = stepper::<Norm, Swiglu>(&decoder::Config::toy(2, 128));
    let stored = float_weights(&g, 3);
    let mut eng = match links {
        Some([sums, ctrl]) => {
            let place = Place::mesh(2, Vec::new(), false);
            let c: Box<dyn Transport> = Box::new(ctrl);
            Engine::open_ranked(g, 128, (recipe, &settings), place, sums, c).unwrap()
        }
        None => Engine::open(g, 128, recipe, &settings).unwrap(),
    };
    eng.load(&stored).unwrap();
    eng
}
#[test]
fn disk_kv_restores() {
    let mut opts = Options::default();
    assert!(opts.flag("--kv-store", "ram:,size=4G".into()).is_some());
    assert!(
        opts.flag("--kv-store", "ssd:/tmp/kv,size=8G,persist=on".into())
            .is_some()
    );
    assert!(opts.flag("--kv-keep", "sessions".into()).is_some());
    assert!(opts.flag("--kv-system-after", "2".into()).is_some());
    assert!(opts.flag("--kv-store", "ssd:/tmp/kv".into()).is_none());
    assert!(opts.flag("--kv-keep", "bogus".into()).is_none());
    assert!(opts.flag("--kv-cache-dir", "/tmp/kv".into()).is_none());
    let pid = std::process::id();
    let (d, d_tp) = (
        tessera_testkit::scratch(&format!("{pid}-dk")),
        tessera_testkit::scratch(&format!("{pid}-dktp")),
    );
    let recipe = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let p1: Vec<u32> = (0..70).map(|i| (i * 5 + 1) % 32).collect();
    let p2: Vec<u32> = p1.iter().copied().chain([4, 9, 13]).collect();
    let want = gen_ids(&mut open_disk_eng(None, &recipe), req(&p2, 4));
    let run_one = |eng: &mut Engine, tokens: Vec<u32>| -> Vec<Event> {
        let mut batch = Batch::new(eng, Box::new(Fair));
        batch.reuse();
        batch_events(&mut batch, &tokens, 4)
    };
    let ssd_cfg = |dir: &std::path::Path| KvConfig {
        tiers: vec![TierSpec {
            name: "ssd".into(),
            store: StoreKind::Ssd {
                path: dir.to_path_buf(),
                bytes: 1 << 20,
                persist: true,
            },
            keep: Some(Keep::All),
            spare_ram: None,
        }],
        ..KvConfig::default()
    };
    {
        let mut eng = open_disk_eng(None, &recipe);
        eng.set_kv_store(&ssd_cfg(&d)).unwrap();
        let _ = run_one(&mut eng, p1.clone());
        assert_eq!(eng.kv_store_stats().unwrap().saves, 1);
    }
    let mut eng = open_disk_eng(None, &recipe);
    eng.set_kv_store(&ssd_cfg(&d)).unwrap();
    let evs = run_one(&mut eng, p2.clone());
    assert_eq!(evs.first(), Some(&Event::Kept(64)));
    assert_eq!(collect_ids(&evs), want);
    let st = eng.kv_store_stats().unwrap();
    assert_eq!((st.hits, st.saves), (1, 0));
    // Host-RAM tier restores after VRAM eviction without touching disk.
    let mut ram_recipe = recipe.clone();
    ram_recipe.share_kept(128);
    let mut ram_eng = open_disk_eng(None, &ram_recipe);
    ram_eng
        .set_kv_store(&KvConfig::default_ram(1 << 20))
        .unwrap();
    let _ = run_one(&mut ram_eng, p1.clone());
    assert_eq!(ram_eng.kv_store_stats().unwrap().saves, 1);
    let filler: Vec<u32> = (0..70).map(|i| (i * 7 + 3) % 32).collect();
    let _ = run_one(&mut ram_eng, filler);
    let ram_evs = run_one(&mut ram_eng, p2.clone());
    assert_eq!(ram_evs.first(), Some(&Event::Kept(64)));
    assert_eq!(collect_ids(&ram_evs), want);
    assert_eq!(ram_eng.kv_store_stats().unwrap().hits, 1);
    let run_tp = |tokens: Vec<u32>| -> Vec<Event> {
        let [[sums, others], [control, told]] = loopback_links();
        let (r1, fd) = (recipe.clone(), d_tp.clone());
        let f = std::thread::spawn(move || {
            let mut e = open_disk_eng(Some([others, told]), &r1);
            e.set_kv_store(&ssd_cfg(&fd)).unwrap();
            e.follow().unwrap();
        });
        let mut lead = open_disk_eng(Some([sums, control]), &recipe);
        lead.set_kv_store(&ssd_cfg(&d_tp)).unwrap();
        let evs = run_one(&mut lead, tokens);
        lead.dismiss().unwrap();
        f.join().unwrap();
        evs
    };
    let _ = run_tp(p1);
    let evs = run_tp(p2);
    assert_eq!(evs.first(), Some(&Event::Kept(64)));
    assert_eq!(collect_ids(&evs), want);
    for dir in [d, d_tp] {
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
