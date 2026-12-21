use super::recall_test::{excerpt_of, last_msg, turns};
use super::store::RecallStore;
use super::{DiskRecall, EmbedFn, RecallConfig};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_engine::progress::Progress;

#[test]
fn vec_sidecar_reopen() {
    let dir = tessera_testkit::Scratch::new("recall-vecs-reopen");
    let mk_embed = |ctr: Arc<AtomicUsize>| -> EmbedFn {
        Box::new(move |text: &str| {
            ctr.fetch_add(1, Ordering::Relaxed);
            let low = text.to_ascii_lowercase();
            let v = if low.contains("aurora") || low.contains("northern lights") {
                vec![2.0, 0.0, 0.0, 0.0]
            } else if low.contains("zephyr") || low.contains("west wind") {
                vec![0.0, 2.0, 0.0, 0.0]
            } else {
                vec![0.0, 0.0, 0.0, 1.0]
            };
            Some(v)
        })
    };
    let mut cfg = RecallConfig::cold(dir.to_path_buf());
    cfg.window_turns = 2;
    let c1 = Arc::new(AtomicUsize::new(0));
    let rec = DiskRecall::open(
        cfg.clone(),
        Some(mk_embed(c1.clone())),
        &Progress::default(),
    )
    .unwrap();
    let chat = "Aurora station code is AUR-11.|Ok.|Zephyr wind speed is 42kt.|Ok.|Filler.|Ok.|Describe northern lights? What about west wind?";
    let mut msgs = turns(chat);
    rec.augment_messages(&mut msgs);
    let ex = excerpt_of(last_msg(&msgs));
    assert!(ex.contains("AUR-11") && ex.contains("42kt") && c1.load(Ordering::Relaxed) >= 4);
    drop(rec);
    // Reopen reuses persisted BF16 vectors without re-embedding history.
    let c2 = Arc::new(AtomicUsize::new(0));
    let rec2 = DiskRecall::open(cfg, Some(mk_embed(c2.clone())), &Progress::default()).unwrap();
    assert_eq!(c2.load(Ordering::Relaxed), 0);
    let mut msgs2 = turns(chat);
    rec2.augment_messages(&mut msgs2);
    let ex2 = excerpt_of(last_msg(&msgs2));
    assert!(ex2.contains("AUR-11") && ex2.contains("42kt"));
}

#[test]
fn torn_tail_truncates() {
    use std::io::Write;
    let dir = tessera_testkit::Scratch::new("recall-torn");
    let mut s = RecallStore::open(&dir, 0).unwrap();
    s.append(1, 0, "first surviving record").unwrap();
    drop(s);
    // Append a torn record longer than the next appended record.
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(dir.join("records.bin"))
        .unwrap();
    f.write_all(b"TRCL").unwrap();
    f.write_all(&500u32.to_le_bytes()).unwrap();
    f.write_all(&[b'x'; 200]).unwrap();
    drop(f);
    let mut s = RecallStore::open(&dir, 0).unwrap();
    assert_eq!(
        s.next_record().unwrap().unwrap().text,
        "first surviving record"
    );
    assert!(s.next_record().unwrap().is_none());
    s.append(1, 1, "short").unwrap();
    drop(s);
    let mut s = RecallStore::open(&dir, 0).unwrap();
    assert_eq!(
        s.next_record().unwrap().unwrap().text,
        "first surviving record"
    );
    assert_eq!(s.next_record().unwrap().unwrap().text, "short");
    assert!(s.next_record().unwrap().is_none());
}
