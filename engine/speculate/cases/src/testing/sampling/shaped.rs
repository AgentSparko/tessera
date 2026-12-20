//! Solo sampled answers on a target rounding by launch.

use super::super::helpers::open_mtp;
use tessera_engine::qwen4_exp::{self, Moe};
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_target, req};
use tessera_engine::{Batch, Engine, Fair, PleStore, Request, Sampling};
use tessera_engine_hooks::{Error, Head, Hooks, Lanes, Pick, Row, TapsBuf, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::Knobs;
use tessera_speculate::{MtpDrafter, MtpSpeculate};
use tessera_testkit::{Noise, weights};

/// Logit shift once a prompt row left plain's launch.
const SHIFT: f32 = 1.0;

/// Prompt state keeps its feeding launch's bits.
struct Shaped<'a> {
    inner: &'a mut Engine,
    /// Plain feeds these prompt rows in one launch.
    prompt: usize,
    /// A launch fed part of the prompt: later logits move.
    moved: bool,
}

impl Shaped<'_> {
    fn saw(&mut self, rows: &[Row]) {
        let fed = rows.iter().filter(|r| (r.position as usize) < self.prompt);
        let n = fed.count();
        self.moved |= n > 0 && n != self.prompt;
    }

    fn shift(&self, logits: &mut [f32], vocab: usize) {
        if !self.moved {
            return;
        }
        for (i, v) in logits.iter_mut().enumerate() {
            let h = ((i % vocab) as u32).wrapping_mul(0x9e37_79b9) >> 24;
            *v += SHIFT * (h as f32 / 127.5 - 1.0);
        }
    }
}

impl Hooks for Shaped<'_> {
    crate::fwd_hooks_common!(@base);

    fn lanes(&self) -> Option<&Lanes> {
        Hooks::lanes(self.inner)
    }

    fn knob(&self, kernel: &str, name: &str) -> Option<usize> {
        Hooks::knob(self.inner, kernel, name)
    }

    fn vocab(&self) -> Option<usize> {
        Hooks::vocab(self.inner)
    }

    fn warm_ple(&mut self, rows: Vec<Row>) {
        Hooks::warm_ple(self.inner, rows);
    }

    fn hint_next_ple(&mut self, rows: Vec<Row>) {
        Hooks::hint_next_ple(self.inner, rows);
    }

    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.saw(rows);
        self.inner.step_verify_rows(rows, picks)
    }

    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.saw(rows);
        self.inner.fill_local(rows)
    }

    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error> {
        self.saw(rows);
        self.inner.step_taps_only(rows)
    }

    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.saw(rows);
        self.inner.launch_local(rows, picks, head, taps, peek)
    }

    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.saw(rows);
        let (mut logits, vocab, buf) = self.inner.logits_local(rows, picks, taps, peek)?;
        self.shift(&mut logits, vocab);
        Ok((logits, vocab, buf))
    }
}

/// Card sampling with `seed`.
fn card(seed: u64) -> Sampling {
    Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        seed: Some(seed),
        ..Sampling::default()
    }
}

/// Tiny MTP pair: `seqs` slots, knobs on its targets.
struct Pair {
    tg: Graph,
    mg: Graph,
    tw: Vec<Tensor>,
    mw: Vec<Tensor>,
    knobs: Knobs,
}

impl Pair {
    fn new(seqs: u64, knobs: &str) -> Self {
        let mut c = qwen4_exp::Config::tiny();
        (c.stack.max_seqs, c.stack.max_context) = (seqs, 48);
        c.stack.taps = vec![qwen4_exp::mtp_tap_layer(&c)];
        let (tg, mg) = (
            qwen4_exp::stepper::<Moe>(&c),
            qwen4_exp::mtp_stepper::<Moe>(&qwen4_exp::mtp_config(&c)),
        );
        let (tw, mw) = (weights(&tg, &mut Noise(71)), weights(&mg, &mut Noise(73)));
        let mut set = Knobs::default();
        if !knobs.is_empty() {
            set.parse(knobs).unwrap();
        }
        Self {
            tg,
            mg,
            tw,
            mw,
            knobs: set,
        }
    }

    fn target(&self) -> Engine {
        let mut t = open_target(&self.tg, &self.tw, 48, &host_settings());
        t.set_ple(PleStore::open(tessera_engine::testing::ple_table().1).unwrap());
        t.set_knobs(&self.knobs);
        t
    }

    fn drafter(&self) -> MtpDrafter {
        open_mtp(&self.mg, &self.mw, 48, &host_settings())
    }
}

/// One-slot plain and solo MTP sampled answers match.
pub fn solo_sampled_launches() {
    let pair = Pair::new(1, "spec:exact_sampled=1");
    let exact = |k: &str, n: &str| (k, n) == ("spec", "exact_sampled");
    let on = move |k: &str, n: &str| exact(k, n).then_some(1);
    let mut plain = pair.target();
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let prompts: [&[u32]; 3] = [&[1, 3, 5, 2, 7, 4, 6, 8], &[4, 2, 6, 1, 7], &[9, 8, 7]];
    let (mut same, mut asked, mut stops) = (0, 0, 0);
    for depth in [1, 3] {
        for (p, prompt) in prompts.iter().enumerate() {
            for seed in 1..=6 {
                let mk = |stop: &[u32]| Request {
                    sampling: card(seed),
                    stop: stop.to_vec(),
                    ..req(prompt, 12)
                };
                // The last prompt stops on its first token.
                let stop = match p {
                    2 => gen_ids(&mut plain, mk(&[]))[..1].to_vec(),
                    _ => Vec::new(),
                };
                let want = gen_ids(&mut plain, mk(&stop));
                stops += usize::from(want.is_empty());
                let mut shaped = Shaped {
                    inner: &mut target,
                    prompt: prompt.len(),
                    moved: false,
                };
                let mut sp = MtpSpeculate::new(&mut shaped, &mut drafter, depth)
                    .unwrap()
                    .with_knobs(on);
                let (got, _) = super::super::spec_events(|e| sp.generate(mk(&stop), e));
                same += usize::from(collect_ids(&got) == want);
                asked += 1;
            }
        }
    }
    eprintln!("solo sampled launches: {same}/{asked} match plain, {stops} first-token stops");
    assert!(stops > 0, "first-token stop never ran");
    assert_eq!(same, asked, "solo answers left plain");
}

/// Knob-off answers hashed by the prior build.
const OFF_ANSWERS: u64 = 0xedae_06f7_113e_76c9;

/// Knob off: plain and solo MTP answers stay unchanged.
pub fn knob_off_answers() {
    let pair = Pair::new(2, "");
    let mk = |seed| Request {
        sampling: card(seed),
        ..req(&[1, 3, 5, 2, 7, 4, 6, 8], 12)
    };
    let mut all = Vec::new();
    let mut plain = pair.target();
    for seed in 1..=6 {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut batch = Batch::new(&mut plain, Box::new(Fair));
        batch.budget(3);
        batch.submit(mk(seed), Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
        drop(batch);
        all.push(collect_ids(&rx.try_iter().collect::<Vec<_>>()));
    }
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    for depth in [1, 3] {
        let mut sp = MtpSpeculate::new(&mut target, &mut drafter, depth)
            .unwrap()
            .with_knobs(|_: &str, _: &str| None)
            .with_prefill_chunk(3);
        for seed in 1..=6 {
            let (got, _) = super::super::spec_events(|e| sp.generate(mk(seed), e));
            all.push(collect_ids(&got));
        }
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &id in all.iter().flat_map(|ids| ids.iter().chain([&u32::MAX])) {
        hash = (hash ^ u64::from(id)).wrapping_mul(0x100_0000_01b3);
    }
    assert_eq!(hash, OFF_ANSWERS, "knob off changed answers: {all:?}");
}
