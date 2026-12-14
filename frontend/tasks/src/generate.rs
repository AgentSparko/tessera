//! Generation through the engine thread's queue.

use crate::api::{
    AudioCodec, Chat, Diarization, Diarize, DiarizeRequest, Finish, Generator, LiveSequence,
    Params, Refused, Score, Sink, Step, StepLogprob, Tokens, ToolChoice, TopLogprob, image_slots,
};
use crate::audio::AudioTower;
use crate::guided::Guides;
use crate::loopguard::{Action, Ask, LoopGuard, Spec};
use crate::scopes;
use crate::vision::tower::VisionTower;
use crate::{Error, Spool, Stops};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, mpsc};
use tessera_chat::{EDGE_MARK, Message, PLAIN_MARK, RenderOptions, ResponseParser, Template};
use tessera_engine::{
    Event, PhaseState, Read, Reason, Request, SpecStats, Stacked, ThinkLimit, ThinkPhase, TokenSeq,
    VisualPrompt,
};
use tessera_tokenize::hf::Hf;

mod live;

/// Work for the engine thread's batch, run between steps.
pub type Command = Box<dyn FnOnce(&mut tessera_engine::Batch<'_>) + Send>;

/// A queued request, its sink, and its waiting guard.
pub struct Job {
    pub request: Request,
    pub sink: tessera_engine::Sink,
    /// Run this instead of submitting the request.
    pub live: Option<Command>,
    _queued: tessera_engine::metrics::QueuedGuard,
}

impl Job {
    /// Queues a request and counts it as waiting.
    pub fn new(request: Request, sink: tessera_engine::Sink) -> Self {
        Self {
            request,
            sink,
            live: None,
            _queued: tessera_engine::metrics::QueuedGuard::enter(),
        }
    }

    /// Queues a command for the engine thread's batch.
    pub fn command(run: Command) -> Self {
        Self {
            live: Some(run),
            ..Self::new(Request::default(), Box::new(|_| false))
        }
    }

    /// Removes the job and releases its waiting count.
    pub fn into_parts(self) -> (Request, tessera_engine::Sink) {
        (self.request, self.sink)
    }
}

pub struct Generate {
    pub tokenizer: Hf,
    pub template: Option<Template>,
    pub response: Option<ResponseParser>,
    /// Ids that end an answer.
    pub stop: Vec<u32>,
    pub steer: Steer,
    /// Whether the engine samples. `false` refuses a temperature
    /// above zero.
    pub sampling: bool,
    /// Vision tower runner for multimodal chat prompts.
    pub vision: Option<Arc<VisionTower>>,
    /// Audio encoder runner for speech-to-text prompts.
    pub audio: Option<Arc<AudioTower>>,
    /// The server's loop guard (`--loop-guard`). None is off.
    pub loop_guard: Option<Spec>,
}

/// The guides an engine thread applies.
pub enum Steer {
    /// Penalties, and formats when guides are given.
    Guided(Option<Arc<dyn Guides>>),
    /// None: the named serving mode cannot apply guides.
    Unguided(&'static str),
}

impl Generate {
    /// Marks prompt data for models whose encoders keep data apart.
    pub fn mark_data(&mut self, config: Option<&str>) -> Result<(), Error> {
        let Some(template) = self.template.as_mut().filter(|t| t.can_mark(config)) else {
            return Ok(());
        };
        if !template.mark_data(&self.tokenizer.added()) {
            return Err("the chat template changes message data, so marks cannot apply".into());
        }
        self.tokenizer.read_marks(PLAIN_MARK, EDGE_MARK)
    }

    /// The template and messages, calls inlined when it lacks them.
    fn active<'a>(
        &'a self,
        messages: &'a [Message],
    ) -> Result<(&'a Template, Cow<'a, [Message]>), Error> {
        let template = (self.template.as_ref()).ok_or("the model has no chat template")?;
        if messages.is_empty() {
            return Err("no messages".into());
        }
        match &self.response {
            Some(parser) if !template.mentions("tool_calls") => {
                Ok((template, Cow::Owned(parser.inline_calls(messages))))
            }
            _ => Ok((template, Cow::Borrowed(messages))),
        }
    }
}

impl Tokens for Generate {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.tokenizer.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }

    fn encode_chat(&self, prompt: &str) -> Result<Vec<u32>, Error> {
        self.tokenizer.encode_marked(prompt)
    }

    fn encode_data(&self, text: &str) -> Result<Vec<u32>, Error> {
        match &self.template {
            Some(template) => self.tokenizer.encode_marked(&template.mark(text)?),
            None => self.tokenizer.encode_marked(text),
        }
    }
}

impl Chat for Generate {
    fn render(&self, messages: &[Message], think: bool) -> Result<String, Error> {
        self.render_with(messages, think, None)
    }

    fn render_with(
        &self,
        messages: &[Message],
        think: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String, Error> {
        let options = RenderOptions {
            think: (!think).then_some(false),
            reasoning_effort,
            ..RenderOptions::default()
        };
        self.render_options(messages, &options)
    }

    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        let (template, active) = self.active(messages)?;
        Ok(template.render_options(&active, options)?)
    }

    fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<(String, Vec<usize>), Error> {
        let (template, active) = self.active(messages)?;
        if let Some((mark, wrapped)) = self.vision.as_deref().and_then(VisionTower::image_marks) {
            return Ok(template.render_multimodal(&active, options, mark, wrapped)?);
        }
        let prompt = template.render_options(&active, options)?;
        Ok((prompt, image_slots(&active)))
    }

    fn response(&self) -> Option<&ResponseParser> {
        self.response.as_ref()
    }

    fn data(&self, text: &str) -> Result<String, Error> {
        match &self.template {
            Some(template) => Ok(template.mark(text)?.into_owned()),
            None => Ok(text.into()),
        }
    }

    fn marks_data(&self) -> bool {
        self.template.as_ref().is_some_and(Template::marks_data)
    }
}

/// Answers through an engine thread's queue.
pub struct Queued {
    pub generate: Arc<Generate>,
    pub jobs: Mutex<mpsc::Sender<Job>>,
    /// Called after each job enters the queue.
    pub sent: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Speech lead when live commands are enabled.
    pub live: Option<u64>,
    pub speech_start: Option<Box<dyn Fn() -> Box<dyn Send> + Send + Sync>>,
}

impl Queued {
    fn send(&self, job: Job) -> Result<(), Error> {
        let jobs = self.jobs.lock().map_err(|_| "the engine stopped")?;
        jobs.send(job).map_err(|_| "the engine stopped")?;
        drop(jobs);
        if let Some(sent) = &self.sent {
            sent();
        }
        Ok(())
    }
}

impl Diarize for Queued {
    fn diarizer_model(&self) -> Option<&'static str> {
        self.generate
            .audio
            .as_deref()
            .and_then(AudioTower::diarizer_model)
    }

    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error> {
        let aud = self
            .generate
            .audio
            .as_ref()
            .ok_or("the model does not diarize audio")?;
        aud.diarize_with(&self.generate.tokenizer, req, |prompt, vis, params| {
            let (tx, rx) = mpsc::channel();
            self.generate_visual(
                prompt,
                Some(vis),
                params,
                Box::new(move |s| tx.send(s).is_ok()),
            )?;
            let mut ids = Vec::new();
            for step in rx {
                match step {
                    Step::Token { id, .. } => ids.push(id),
                    Step::Done { .. } => break,
                    _ => {}
                }
            }
            Ok(ids)
        })
    }
}

impl Generator for Queued {
    fn supports_guides(&self) -> bool {
        matches!(self.generate.steer, Steer::Guided(_))
    }

    fn vision_model(&self) -> Option<&'static str> {
        self.generate.vision.as_deref().map(VisionTower::model_name)
    }

    fn audio_codec(&self) -> Option<&'static dyn AudioCodec> {
        self.generate.audio.as_deref().map(AudioTower::codec)
    }

    fn prepare_audio(
        &self,
        prompt: Vec<u32>,
        pcm_16k: &[f32],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let aud = self.generate.audio.as_ref();
        aud.ok_or("this model has no audio encoder")?
            .encode(prompt, pcm_16k)
    }

    fn prepare_visual(
        &self,
        prompt: Vec<u32>,
        images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let vis = self.generate.vision.as_ref();
        vis.ok_or("this model has no vision tower")?
            .encode(prompt, images)
    }

    fn generate(&self, prompt: Vec<u32>, params: Params, sink: Sink) -> Result<(), Error> {
        self.generate_visual(prompt, None, params, sink)
    }

    fn generate_visual(
        &self,
        prompt: Vec<u32>,
        visual: Option<VisualPrompt>,
        params: Params,
        sink: Sink,
    ) -> Result<(), Error> {
        let watch = self.watch(&prompt, &visual, &params)?;
        let request = self.generate.request(prompt, &[], visual, &params, 0)?;
        let answer = Answer::new(self.generate.clone(), params, sink, watch);
        self.send(Job::new(request, answer.into_sink()))
    }

    fn speech_priority(&self) -> Option<Box<dyn Send>> {
        self.speech_start.as_ref().map(|start| start())
    }

    fn speech_lead_ms(&self) -> u64 {
        self.live.unwrap_or_default()
    }

    fn open_live(&self) -> Result<Option<Box<dyn LiveSequence>>, Error> {
        if self.live.is_none() {
            return Ok(None);
        }
        let jobs = self.jobs.lock().map_err(|_| "the engine stopped")?.clone();
        let line = live::Line::new(jobs, self.sent.clone());
        Ok(Some(Box::new(live::Live::open(
            line,
            self.generate.clone(),
        )?)))
    }
}

impl Generate {
    /// The engine request resuming `reply` after `made` answer tokens.
    fn request(
        &self,
        prompt: Vec<u32>,
        reply: &[u32],
        visual: Option<VisualPrompt>,
        params: &Params,
        made: usize,
    ) -> Result<Request, Error> {
        let mut guides = Vec::new();
        let key = match params.penalties.neutral() {
            true => params.thinking.key().or(params.sequence.key()),
            false => Some("presence_penalty"),
        };
        let made_guides = match &self.steer {
            Steer::Guided(made) => made.as_ref(),
            Steer::Unguided(mode) => {
                match params
                    .format
                    .as_ref()
                    .map(|_| "response_format")
                    .or(key)
                    .or((params.min_tokens > 0).then_some("min_tokens"))
                    .or((params.tool_choice != ToolChoice::Auto).then_some("tool_choice"))
                {
                    Some(field) => {
                        let why = format!("{mode} does not support formats or penalties");
                        return Err(Box::new(Refused(why, field)));
                    }
                    None => None,
                }
            }
        };
        match (&params.format, made_guides) {
            (None, _) => {}
            (Some(format), Some(made)) => guides.push(made.guide(format)?),
            (Some(_), None) => {
                let why = "this model was loaded without guided decoding";
                return Err(Box::new(Refused(why.into(), "response_format")));
            }
        }
        if !params.sampling.greedy() && !self.sampling {
            let field = if params.sampling.temperature > 0.0 {
                "temperature"
            } else {
                "think_temperature"
            };
            let why = "this model was loaded for greedy decoding only";
            return Err(Box::new(Refused(why.into(), field)));
        }
        if key.is_some() {
            let parser = self.response.as_ref();
            guides.push(scopes::guide(parser, &self.tokenizer, params, &prompt)?);
        }
        let marked;
        let forced = match &params.tool_choice {
            ToolChoice::Function(name) => {
                let data = self.data(name)?;
                marked = (data != *name).then(|| Params {
                    tool_choice: ToolChoice::Function(data),
                    ..params.clone()
                });
                marked.as_ref().unwrap_or(params)
            }
            _ => params,
        };
        if let Some(guide) = scopes::tool_guide(self.response.as_ref(), &self.tokenizer, forced)? {
            guides.push(guide);
        }
        let response = self.response.as_ref();
        let mut think = scopes::think_limit(response, &self.tokenizer, params)?;
        let mut think_phase = scopes::think_phase(response, &self.tokenizer, params)?;
        let mut guide = Stacked::of(guides);
        let tokens = match reply {
            [] => prompt,
            _ => {
                if let Some(g) = guide.as_mut() {
                    for &id in reply {
                        g.accept(id)?;
                    }
                }
                think = think.map(|l| {
                    let t = l.of(reply);
                    let budget = l.budget.saturating_sub(t.spent);
                    let inside = t.inside;
                    ThinkLimit {
                        budget,
                        inside,
                        ..l
                    }
                });
                if let Some(p) = think_phase.as_mut() {
                    p.inside = reply.iter().fold(p.start(), |s, &id| p.after(s, id)).inside;
                }
                [prompt, reply.to_vec()].concat()
            }
        };
        Ok(Request {
            tokens,
            max_tokens: params.max_tokens - made,
            min_tokens: params.min_tokens.saturating_sub(made),
            stop: self.stop.clone(),
            guide,
            sampling: params.sampling,
            logprobs: params.logprobs,
            think,
            think_phase,
            visual,
            ..Request::default()
        })
    }
}

impl Queued {
    /// The loop guard for an answer, when on.
    fn watch(
        &self,
        prompt: &[u32],
        visual: &Option<VisualPrompt>,
        params: &Params,
    ) -> Result<Option<Box<Watch>>, Error> {
        let aside = params
            .logprobs
            .map(|_| "logprobs")
            .or((params.tool_choice != ToolChoice::Auto).then_some("tool_choice"))
            .or(params.format.as_ref().map(|_| "response_format"));
        let server = self.generate.loop_guard.as_ref();
        let Some(spec) = params.loop_guard.resolve(server, aside)? else {
            return Ok(None);
        };
        let generate = &self.generate;
        let response = generate.response.as_ref();
        let Some((open, close, ids)) = loopguard_marks(response, &generate.tokenizer) else {
            if params.loop_guard == Ask::Server {
                return Ok(None);
            }
            let why = "loop_guard needs think markers of 4 tokens or fewer";
            return Err(Box::new(Refused(why.into(), "loop_guard")));
        };
        let phrase = generate.tokenizer.encode(&spec.text)?;
        let limit = scopes::think_limit(response, &generate.tokenizer, params)?;
        let phase = ThinkPhase {
            open,
            close,
            inside: params.starts_thinking,
        };
        let phase_state = phase.start();
        let jobs = self.jobs.lock().map_err(|_| "the engine stopped")?;
        Ok(Some(Box::new(Watch {
            guard: LoopGuard::new(spec, phrase, ids),
            prompt: prompt.to_vec(),
            visual: visual.clone(),
            params: params.clone(),
            reply: Vec::new(),
            phase,
            phase_state,
            closed: false,
            limit,
            queue: jobs.clone(),
            sent: self.sent.clone(),
            cut: false,
        })))
    }
}

/// Think markers up to four tokens, plus guard close ids.
fn loopguard_marks(
    response: Option<&ResponseParser>,
    tokenizer: &Hf,
) -> Option<(TokenSeq, TokenSeq, Vec<u32>)> {
    let (open, close) = scopes::think_markers(response, tokenizer)?;
    let close_ids = close.as_slice();
    let text = response?
        .markers()
        .think_close
        .into_iter()
        .find(|m| tokenizer.encode(m.trim()).ok().as_deref() == Some(close_ids))?;
    let ids = tokenizer.encode(&format!("\n{}\n\n", text.trim())).ok();
    let ids = ids
        .filter(|ids| ids.windows(close_ids.len()).any(|w| w == close_ids))
        .unwrap_or_else(|| close_ids.to_vec());
    Some((open, close, ids))
}

/// One answer's loop guard and what its next run needs.
struct Watch {
    guard: LoopGuard,
    prompt: Vec<u32>,
    visual: Option<VisualPrompt>,
    params: Params,
    /// The answer so far, each token once.
    reply: Vec<u32>,
    phase: ThinkPhase,
    phase_state: PhaseState,
    /// Whether a think block closed. The guard then stops.
    closed: bool,
    /// The request's thinking budget, over the whole answer.
    limit: Option<ThinkLimit>,
    queue: mpsc::Sender<Job>,
    sent: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The run ended to resume after the guard's tokens.
    cut: bool,
}

impl Watch {
    /// Tracks the think block. Returns the guard's action.
    fn saw(&mut self, id: u32, made: usize) -> Option<Action> {
        self.reply.push(id);
        let was = self.phase_state.inside;
        self.phase_state = self.phase.after(self.phase_state, id);
        if !was {
            return None;
        }
        if !self.phase_state.inside {
            self.closed = true;
        }
        if self.closed {
            return None;
        }
        let (hit, action) = self.guard.push(id, &self.prompt)?;
        let g = &self.guard;
        let what = match &action {
            None => "logged only",
            Some(a) if a.closes => "put in the phrase and the close",
            Some(_) => "put in the phrase",
        };
        eprintln!(
            "loop guard ({}) trigger {}/{} at answer token {made} (thinking token {}): \
             {} tokens repeat {} back, {} copies; {what}",
            g.spec.mode.name(),
            g.triggers,
            g.spec.max,
            hit.at + 1,
            hit.run,
            hit.period,
            hit.copies,
        );
        action
    }

    /// How many of `tokens` the thinking budget lets in.
    fn fits(&self, tokens: &[u32]) -> usize {
        let Some(l) = self.limit else {
            return tokens.len();
        };
        let mut t = l.of(&self.reply);
        let fit = |&&id: &&u32| {
            t = l.after(t, id);
            t.spent <= l.budget
        };
        tokens.iter().take_while(fit).count()
    }

    /// The guard's tokens went into the answer.
    fn inserted(&mut self, tokens: &[u32]) {
        self.guard.inserted(tokens, &self.prompt);
        for &id in tokens {
            self.reply.push(id);
            let was = self.phase_state.inside;
            self.phase_state = self.phase.after(self.phase_state, id);
            self.closed |= was && !self.phase_state.inside;
        }
    }
}

/// One answer's state across the loop guard's engine runs.
struct Answer {
    generate: Arc<Generate>,
    sink: Sink,
    raw: bool,
    spool: Spool,
    stops: Stops,
    tokens: usize,
    /// The first run's kept prompt rows.
    cached: usize,
    /// Whether the loop guard started a later run.
    resumed: bool,
    ended: bool,
    spec: SpecStats,
    pending_lp: Option<StepLogprob>,
    buffered_lps: VecDeque<(usize, StepLogprob)>,
    max_tokens: usize,
    watch: Option<Box<Watch>>,
}

impl Answer {
    fn new(generate: Arc<Generate>, params: Params, sink: Sink, watch: Option<Box<Watch>>) -> Self {
        Self {
            generate,
            sink,
            raw: params.raw,
            spool: Spool::default(),
            stops: Stops::new(params.stop),
            tokens: 0,
            cached: 0,
            resumed: false,
            ended: false,
            spec: SpecStats::default(),
            pending_lp: None,
            buffered_lps: VecDeque::new(),
            max_tokens: params.max_tokens,
            watch,
        }
    }

    /// The engine sink for this answer's next run.
    fn into_sink(self) -> tessera_engine::Sink {
        let mut slot = Some(self);
        Box::new(move |event| {
            let Some(answer) = slot.as_mut() else {
                return false;
            };
            let done = matches!(event, Event::Done(_));
            let go = answer.event(event);
            if done
                && answer.watch.as_ref().is_some_and(|w| w.cut)
                && let Some(answer) = slot.take()
            {
                answer.resume();
            }
            go
        })
    }

    /// Resumes from the prompt, answer and guard tokens.
    fn resume(mut self) {
        let Some(mut w) = self.watch.take() else {
            return;
        };
        w.cut = false;
        self.resumed = true;
        let (prompt, visual) = (w.prompt.clone(), w.visual.clone());
        let request = self
            .generate
            .request(prompt, &w.reply, visual, &w.params, self.tokens);
        let (queue, sent) = (w.queue.clone(), w.sent.clone());
        self.watch = (!w.guard.spent()).then_some(w);
        let request = match request {
            Ok(request) => request,
            Err(e) => {
                eprintln!("loop guard: cannot go on: {e}");
                self.done(Finish::Stop);
                return;
            }
        };
        if queue.send(Job::new(request, self.into_sink())).is_ok()
            && let Some(sent) = sent
        {
            sent();
        }
    }

    fn event(&mut self, event: Event) -> bool {
        if self.ended {
            return false;
        }
        match event {
            Event::Kept(rows) => {
                if !self.resumed {
                    self.cached = rows;
                }
                true
            }
            Event::Scores(_) => true,
            Event::Spec { drafted, accepted } => {
                self.spec.record(drafted, accepted);
                true
            }
            Event::Logprob(lp) => {
                let entry_for = |id: u32, logprob: f32| {
                    let token = self.generate.tokenizer.decode_raw(&[id]);
                    TopLogprob {
                        bytes: token.as_bytes().to_vec(),
                        token,
                        logprob,
                    }
                };
                let chosen = entry_for(lp.token, lp.logprob);
                let top_logprobs = lp
                    .top
                    .into_iter()
                    .map(|(tid, score)| entry_for(tid, score))
                    .collect();
                self.pending_lp = Some(StepLogprob {
                    token: chosen.token,
                    bytes: chosen.bytes,
                    logprob: chosen.logprob,
                    top_logprobs,
                });
                true
            }
            Event::Token(id) => {
                if !self.token(id) {
                    return false;
                }
                let made = self.tokens;
                match self.watch.as_mut().and_then(|w| w.saw(id, made)) {
                    Some(action) => self.put_in(action),
                    None => true,
                }
            }
            Event::Done(_) if self.watch.as_ref().is_some_and(|w| w.cut) => false,
            Event::Done(reason) => {
                let finish = match reason {
                    Reason::Stop | Reason::Guide => Finish::Stop,
                    Reason::Length | Reason::Context => Finish::Length,
                };
                self.done(finish)
            }
        }
    }

    /// One answer token to the sink. False ends the run.
    fn token(&mut self, id: u32) -> bool {
        self.tokens += 1;
        let tokens = self.tokens;
        let lp = self.pending_lp.take();
        let generate = &self.generate;
        let raw = self.raw;
        let piece = self.spool.push(id, |ids| match raw {
            true => generate.tokenizer.decode_raw(ids),
            false => generate.tokenizer.decode(ids),
        });
        if self.stops.is_buffering() {
            if let Some(entry) = lp {
                self.buffered_lps.push_back((tokens, entry));
            }
            let (parts, cut) = self.stops.push_tagged(tokens, &piece);
            for (token, text) in parts {
                if !self.send_text(token, text) {
                    self.ended = true;
                    return false;
                }
            }
            if cut {
                self.ended = true;
                self.finish(String::new(), Finish::Stop);
                return false;
            }
            true
        } else {
            let (text, cut) = self.stops.push(&piece);
            if !cut
                && let Some(entry) = lp
                && !(self.sink)(Step::Logprob(entry))
            {
                self.ended = true;
                return false;
            }
            if cut {
                self.ended = true;
                self.finish(text, Finish::Stop);
                return false;
            }
            (self.sink)(Step::Token { id, text })
        }
    }

    /// Buffered text for `token`, after its logprob entry if any.
    fn send_text(&mut self, token: usize, text: String) -> bool {
        if self.buffered_lps.front().is_some_and(|(t, _)| *t == token)
            && let Some((_, entry)) = self.buffered_lps.pop_front()
            && !(self.sink)(Step::Logprob(entry))
        {
            return false;
        }
        (self.sink)(Step::Text { token, text })
    }

    /// The guard's tokens, up to `max_tokens` and the budget.
    fn put_in(&mut self, action: Action) -> bool {
        let fits = self.watch.as_ref().map_or(0, |w| w.fits(&action.tokens));
        let room = self.max_tokens.saturating_sub(self.tokens);
        if fits == 0 && room > 0 {
            // The budget's own close comes next.
            return true;
        }
        let tokens = &action.tokens[..fits.min(room)];
        for &id in tokens {
            if !self.token(id) {
                return false;
            }
        }
        let Some(w) = self.watch.as_mut() else {
            return false;
        };
        w.inserted(tokens);
        match self.tokens >= self.max_tokens {
            true => {
                self.done(Finish::Length);
            }
            false => w.cut = true,
        }
        false
    }

    /// Flushes held text, then sends `Done`.
    fn done(&mut self, finish: Finish) -> bool {
        self.ended = true;
        if self.stops.is_buffering() {
            for (token, text) in self.stops.rest_tagged() {
                if !self.send_text(token, text) {
                    return false;
                }
            }
            self.finish(String::new(), finish);
        } else {
            let rest = self.stops.rest();
            self.finish(rest, finish);
        }
        false
    }

    /// Sends speculative totals, then the terminal `Done` step.
    fn finish(&mut self, text: String, finish: Finish) {
        let (tokens, cached) = (self.tokens, self.cached);
        if self.spec.steps > 0 {
            let _ = (self.sink)(Step::Spec(std::mem::take(&mut self.spec)));
        }
        let _ = (self.sink)(Step::Done {
            text,
            finish,
            tokens,
            cached,
        });
    }
}

impl Score for Queued {
    fn score(&self, prompt: Vec<u32>, reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error> {
        let request = Request {
            tokens: prompt,
            reads,
            ..Request::default()
        };
        let (sink, taken) = mpsc::channel();
        self.send(Job::new(request, Box::new(move |e| sink.send(e).is_ok())))?;
        for event in taken {
            match event {
                Event::Scores(scores) => return Ok(scores),
                Event::Done(_) => break,
                _ => {}
            }
        }
        Err("the prompt and reads do not fit the context".into())
    }
}
