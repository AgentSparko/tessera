use std::thread;
use tessera_engine_comm::{Link, Memory, Put, Span};

#[test]
fn self_overlap_put() {
    let mut ranks = Memory::ranks(1, &[64, 32]);
    let data: Vec<u8> = (0..16u8).collect();
    ranks[0].write(Span::new(0, 0, 16), &data).unwrap();
    // Overlapping copy within the same region and separate flag region.
    ranks[0]
        .put(Put {
            to: 0,
            from: Span::new(0, 0, 16),
            into: Span::new(0, 4, 16),
            flag: Span::new(1, 0, 16),
            words: [0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00],
            tag: 42,
        })
        .unwrap();
    let got = ranks[0].read(Span::new(0, 4, 16)).unwrap();
    assert_eq!(got, data);
    assert_eq!(
        ranks[0].load(Span::new(1, 0, 8)).unwrap(),
        0x1122_3344_5566_7788
    );
    assert_eq!(
        ranks[0].load(Span::new(1, 8, 8)).unwrap(),
        0x99aa_bbcc_ddee_ff00
    );
    let mut done = Vec::new();
    ranks[0].poll(&mut done).unwrap();
    assert_eq!(done, [42]);
}

#[test]
fn concurrent_puts() {
    let mut ranks = Memory::ranks(2, &[128]);
    let (r1, r0) = (ranks.pop().unwrap(), ranks.pop().unwrap());
    let run = |mut r: Memory, to: u32, add: u8, mult: u64, off: u64| {
        thread::spawn(move || {
            for i in 1..=200u64 {
                r.write(Span::new(0, 0, 32), &[(i as u8).wrapping_add(add); 32])
                    .unwrap();
                r.put(Put {
                    to,
                    from: Span::new(0, 0, 32),
                    into: Span::new(0, 32, 32),
                    flag: Span::new(0, 64, 16),
                    words: [i, i + mult - 1],
                    tag: i,
                })
                .unwrap();
                r.word(to, Span::new(0, 80, 8), i * mult, i + off).unwrap();
            }
            r
        })
    };
    let (t0, t1) = (run(r0, 1, 1, 2, 1000), run(r1, 0, 100, 3, 2000));
    let (r0, r1) = (t0.join().unwrap(), t1.join().unwrap());
    assert_eq!(r1.load(Span::new(0, 64, 8)).unwrap(), 200);
    assert_eq!(r1.load(Span::new(0, 80, 8)).unwrap(), 400);
    assert_eq!(r0.load(Span::new(0, 64, 8)).unwrap(), 200);
    assert_eq!(r0.load(Span::new(0, 80, 8)).unwrap(), 600);
}

#[test]
fn deferred_ordering() {
    let mut ranks = Memory::deferred(2, &[64]);
    let mut done = Vec::new();
    for round in 1..=3u64 {
        let payload = [round as u8; 16];
        ranks[0].write(Span::new(0, 0, 16), &payload).unwrap();
        ranks[0]
            .put(Put {
                to: 1,
                from: Span::new(0, 0, 16),
                into: Span::new(0, 16, 16),
                flag: Span::new(0, 32, 16),
                words: [round, round * 10],
                tag: round,
            })
            .unwrap();
        ranks[0]
            .word(1, Span::new(0, 48, 8), round * 100, round + 10)
            .unwrap();
        // Deferred writes stay invisible until sender polls.
        assert_eq!(ranks[1].load(Span::new(0, 32, 8)).unwrap(), round - 1);
        done.clear();
        ranks[0].poll(&mut done).unwrap();
        assert_eq!(done, [round, round + 10]);
        assert_eq!(ranks[1].read(Span::new(0, 16, 16)).unwrap(), payload);
        assert_eq!(ranks[1].load(Span::new(0, 32, 8)).unwrap(), round);
        assert_eq!(ranks[1].load(Span::new(0, 40, 8)).unwrap(), round * 10);
        assert_eq!(ranks[1].load(Span::new(0, 48, 8)).unwrap(), round * 100);
    }
}
