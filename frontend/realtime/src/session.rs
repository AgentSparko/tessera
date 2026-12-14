//! Modular OpenAI Realtime session driver over WebSocket.

use crate::audio::{AudioFormat, AudioIn};
use crate::dialog::{Action, Dialog};
use crate::metrics;
use crate::protocol::{
    ClientEvent, ProtoError, SessionIntent, SessionPatch, SessionState, buffer_cleared,
    buffer_committed, error_event, parse_client, session_event, speech_started, speech_stopped,
    transcript_delta, transcript_done,
};
use crate::vad::{EnergyVad, TurnManager, TurnMarks, VadAction};
use serde_json::Value;
use std::io::ErrorKind;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tessera_http::Drain;
use tessera_tasks::api::{
    AsrStream, DiarFrameChunk, DiarStream, Refused, StreamAsr, StreamAsrConfig, WordTimestamp,
};
use tessera_ws::{Message, WebSocket, WsSender};

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// One microphone stream and its optional conversation.
pub(crate) struct RealtimeSession {
    asr: Arc<dyn StreamAsr>,
    stream: Box<dyn AsrStream>,
    diar: Option<Box<dyn DiarStream>>,
    audio: AudioIn,
    turns: TurnManager,
    default_lookahead: Option<usize>,
    state: SessionState,
    pub dialog: Option<Dialog>,
    event_seq: u64,
    item_seq: u64,
    current_item: String,
    previous_item: Option<String>,
    turn_text: String,
    turn_audio: bool,
    turn_samples: usize,
    turn_diar: Vec<DiarFrameChunk>,
    current_speaker: Option<String>,
    arrived: Instant,
    marks: Option<TurnMarks>,
    tentative: Option<u32>,
    started: Option<u64>,
    interrupt: bool,
    auto_reply: bool,
    min_words: usize,
}

fn dominant_speaker(chunks: &[DiarFrameChunk], range_ms: Option<(f64, f64)>) -> Option<String> {
    let ns = chunks.first()?.num_speakers;
    if ns == 0 {
        return None;
    }
    let mut totals = vec![0.0f64; ns];
    let mut count = 0usize;
    let mut rel_frame = 0usize;
    for c in chunks {
        let fms = c.frame_ms as f64;
        for f in 0..c.frames {
            let t_ms = (rel_frame + f) as f64 * fms;
            let in_range = range_ms.is_none_or(|(a, b)| t_ms + fms >= a && t_ms <= b);
            if in_range {
                for (s, tot) in totals.iter_mut().enumerate() {
                    *tot += c.probs[f * ns + s] as f64;
                }
                count += 1;
            }
        }
        rel_frame += c.frames;
    }
    if count == 0 {
        return None;
    }
    let (best_s, best_sum) = totals
        .into_iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))?;
    let mean = best_sum / count as f64;
    (mean >= 0.15).then(|| format!("SPEAKER_{best_s:02}"))
}

impl RealtimeSession {
    /// Creates a session and opens its initial [`AsrStream`].
    pub fn open(
        asr: Arc<dyn StreamAsr>,
        model: String,
        intent: SessionIntent,
        config: StreamAsrConfig,
        speaker_diarization: bool,
    ) -> Result<Self, tessera_tasks::Error> {
        let default_lookahead = intent.lookahead(&asr.info().supported_lookaheads);
        let config = StreamAsrConfig {
            lookahead: config.lookahead.or(default_lookahead),
            ..config
        };
        let stream = asr.open_stream(&config)?;
        let diar = if speaker_diarization {
            Some(asr.open_diarizer().ok_or_else(|| {
                Box::new(Refused(
                    "speaker diarization requires --diarizer".into(),
                    "speaker_diarization",
                )) as tessera_tasks::Error
            })?)
        } else {
            None
        };
        let sid = NEXT_SESSION.fetch_add(1, Ordering::Relaxed);
        let format = AudioFormat::default();
        let vad = Some(intent.vad());
        let state = SessionState {
            id: format!("sess_{sid:06}"),
            model,
            intent,
            format,
            asr: config,
            vad,
            speaker_diarization,
        };
        let detector = asr.open_vad().unwrap_or_else(|| Box::new(EnergyVad));
        Ok(Self {
            asr,
            stream,
            diar,
            audio: AudioIn::new(format),
            turns: TurnManager::new(vad, detector),
            default_lookahead,
            state,
            dialog: None,
            event_seq: 0,
            item_seq: 1,
            current_item: format!("item_{sid}_1"),
            previous_item: None,
            turn_text: String::new(),
            turn_audio: false,
            turn_samples: 0,
            turn_diar: Vec::new(),
            current_speaker: None,
            arrived: Instant::now(),
            marks: None,
            tentative: None,
            started: None,
            interrupt: true,
            auto_reply: true,
            min_words: 1,
        })
    }

    fn next_event(&mut self) -> String {
        self.event_seq += 1;
        format!("evt_{}_{}", self.state.id, self.event_seq)
    }

    pub fn id(&self) -> &str {
        &self.state.id
    }

    fn advance_item(&mut self) -> (Option<String>, String) {
        let finished = self.current_item.clone();
        let prev = self.previous_item.replace(finished.clone());
        self.item_seq += 1;
        self.current_item = format!("item_{}_{}", self.state.id, self.item_seq);
        (prev, finished)
    }

    fn send(&mut self, tx: &WsSender, value: Value) -> std::io::Result<()> {
        tx.send_text(&value.to_string())
    }

    fn send_err(&mut self, tx: &WsSender, err: ProtoError) -> std::io::Result<()> {
        let eid = self.next_event();
        self.send(tx, error_event(&eid, &err))
    }

    /// Runs the full WebSocket session loop until close or shutdown.
    pub fn serve(mut self, mut ws: WebSocket) {
        let tx = ws.sender();
        if let Some(dialog) = &self.dialog {
            let feedback = self.turns.semantic(dialog.semantic);
            if dialog.send(Action::Feedback(feedback)).is_err() {
                return;
            }
        }
        let _ = ws.set_read_timeout(Some(Duration::from_millis(250)));
        let _ = ws.set_write_timeout(Some(Duration::from_secs(10)));
        let eid = self.next_event();
        if self
            .send(&tx, session_event(&eid, true, &self.state))
            .is_err()
        {
            return;
        }
        loop {
            if Drain::stopped() {
                let _ = ws.close(1001, "server shutting down");
                return;
            }
            match ws.recv() {
                Ok(Some(Message::Text(text))) => {
                    if self.handle_text(&text, &tx).is_err() {
                        return;
                    }
                }
                Ok(Some(Message::Binary(data))) => {
                    let err = ProtoError::invalid(
                        "unsupported_frame",
                        format!(
                            "binary frames ({} bytes) are unsupported; send JSON events",
                            data.len()
                        ),
                        None,
                        None,
                    );
                    if self.send_err(&tx, err).is_err() {
                        return;
                    }
                }
                Ok(Some(Message::Close(info))) => {
                    if let Some((code, reason)) = info
                        && code != 1000
                        && !reason.is_empty()
                    {
                        return;
                    }
                    return;
                }
                Ok(None) => return,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(_) => return,
            }
        }
    }

    fn handle_text(&mut self, text: &str, tx: &WsSender) -> std::io::Result<()> {
        self.arrived = Instant::now();
        let event = match parse_client(text, self.turns.vad().unwrap_or(self.state.intent.vad())) {
            Ok(ev) => ev,
            Err(err) => return self.send_err(tx, err),
        };
        match event {
            ClientEvent::Update {
                event_id,
                patch,
                config,
            } => {
                let config = if self.dialog.is_some() {
                    match Action::update(&config) {
                        Ok(action) => Some(action),
                        Err(msg) => {
                            return self.send_err(
                                tx,
                                ProtoError::invalid(
                                    "invalid_value",
                                    msg,
                                    Some("session"),
                                    event_id,
                                ),
                            );
                        }
                    }
                } else {
                    None
                };
                self.apply_update(patch, config, event_id, tx)
            }
            ClientEvent::AppendAudio { event_id, audio } => {
                self.handle_append(&audio, event_id, tx)
            }
            ClientEvent::Commit { event_id } => self.handle_commit(event_id, true, tx),
            ClientEvent::Clear => self.handle_clear(tx),
            ClientEvent::Other { event_id, body } => {
                let kind = body["type"].as_str().unwrap_or_default();
                if let Some(dialog) = &self.dialog {
                    return match Action::parse(kind, &body) {
                        Ok(action) => dialog.send(action),
                        Err(msg) => self.send_err(
                            tx,
                            ProtoError::invalid("invalid_value", msg, Some("type"), event_id),
                        ),
                    };
                }
                let err = ProtoError::invalid(
                    "unsupported_event",
                    format!("event `{kind}` is not supported in transcription mode"),
                    Some("type"),
                    event_id,
                );
                self.send_err(tx, err)
            }
        }
    }

    fn reset_turn(&mut self, reset_stream: bool) -> std::io::Result<()> {
        if let Some(d) = &self.dialog {
            d.send(Action::Resume)?;
        }
        self.started = None;
        self.tentative = None;
        self.marks = None;
        self.turn_text.clear();
        self.turn_audio = false;
        self.turn_samples = 0;
        self.turn_diar.clear();
        if reset_stream {
            let _ = self.stream.reset();
        }
        Ok(())
    }

    fn apply_update(
        &mut self,
        patch: SessionPatch,
        config: Option<Action>,
        event_id: Option<String>,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        let mut next_asr = self.state.asr.clone();
        if let Some(lang) = patch.language {
            next_asr.language = lang;
        }
        if let Some(prompt) = patch.prompt {
            next_asr.prompt = prompt;
        }
        if let Some(lookahead) = patch.lookahead {
            next_asr.lookahead = lookahead.or(self.default_lookahead);
        }
        let next_stream = if next_asr != self.state.asr {
            match self.asr.open_stream(&next_asr) {
                Ok(stream) => Some(stream),
                Err(e) => {
                    let err = match e.downcast_ref::<Refused>() {
                        Some(r) => {
                            ProtoError::invalid("invalid_value", r.0.clone(), Some(r.1), event_id)
                        }
                        None => ProtoError::server(e.to_string(), event_id),
                    };
                    return self.send_err(tx, err);
                }
            }
        } else {
            None
        };
        let next_diar = if let Some(sd) = patch.speaker_diarization
            && sd != self.state.speaker_diarization
        {
            if sd {
                let Some(diar) = self.asr.open_diarizer() else {
                    let err = ProtoError::invalid(
                        "diarizer_unavailable",
                        "speaker diarization requires --diarizer",
                        Some("session.speaker_diarization"),
                        event_id,
                    );
                    return self.send_err(tx, err);
                };
                Some(Some(diar))
            } else {
                Some(None)
            }
        } else {
            None
        };
        let asr_changed = next_stream.is_some();
        if let Some(stream) = next_stream {
            self.stream = stream;
            self.state.asr = next_asr;
        }
        if let Some(diar) = next_diar {
            let on = diar.is_some();
            self.diar = diar;
            if !on {
                self.turn_diar.clear();
                self.current_speaker = None;
            }
            self.state.speaker_diarization = on;
        }
        if let Some(fmt) = patch.format {
            self.audio.set_format(fmt);
            self.state.format = fmt;
        }
        let mid_turn = self.turns.in_speech() || self.started.is_some() || self.tentative.is_some();
        if let Some(vad) = patch.vad {
            self.turns.set_vad(vad);
            self.state.vad = vad;
        }
        if asr_changed || (patch.vad.is_some() && mid_turn) {
            if asr_changed {
                self.turns.reset_state();
            }
            self.reset_turn(!asr_changed)?;
        }
        if let (Some(dialog), Some(config)) = (&self.dialog, config) {
            if let Action::Configure { detection, .. } = &config {
                if let Some(on) = detection.interrupt {
                    self.interrupt = on;
                }
                if let Some(on) = detection.respond {
                    self.auto_reply = on;
                }
                if let Some(n) = detection.min_words {
                    self.min_words = n;
                }
                if patch.vad.is_some() {
                    self.tentative = None;
                    if detection.explicit_silence {
                        self.turns.fix_silence();
                    }
                }
            }
            dialog.send(config)?;
        }
        let eid = self.next_event();
        self.send(tx, session_event(&eid, false, &self.state))
    }

    fn confirm(&mut self, tx: &WsSender) -> std::io::Result<()> {
        let Some(start) = self.started else {
            return Ok(());
        };
        let words = self
            .turn_text
            .split_whitespace()
            .filter(|s| s.chars().any(char::is_alphanumeric));
        if words.take(self.min_words).count() < self.min_words {
            return Ok(());
        }
        self.started = None;
        let mut ev = speech_started(&self.next_event(), start, &self.current_item);
        ev["interrupt_response"] = self.interrupt.into();
        self.send(tx, ev)?;
        if self.interrupt
            && let Some(d) = &self.dialog
        {
            d.send(Action::Interrupt)?;
        }
        Ok(())
    }

    fn push_audio(
        &mut self,
        pcm: &[f32],
        event_id: &Option<String>,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        self.turn_audio = true;
        self.turn_samples += pcm.len();
        if let Some(diar) = self.diar.as_mut() {
            match diar.push_pcm_16k(pcm) {
                Ok(chunks) if !chunks.is_empty() => {
                    if let Some(spk) = dominant_speaker(&chunks, None) {
                        self.current_speaker = Some(spk);
                    }
                    self.turn_diar.extend(chunks);
                }
                Ok(_) => {}
                Err(e) => {
                    return self.send_err(tx, ProtoError::server(e.to_string(), event_id.clone()));
                }
            }
        }
        let deltas = match self.stream.push_pcm_16k(pcm) {
            Ok(d) => d,
            Err(e) => {
                self.reset_turn(true)?;
                return self.send_err(tx, ProtoError::server(e.to_string(), event_id.clone()));
            }
        };
        for delta in deltas {
            if !delta.text.is_empty() {
                self.turn_text.push_str(&delta.text);
                let eid = self.next_event();
                let item = self.current_item.clone();
                let spk = self.current_speaker.clone();
                self.send(
                    tx,
                    transcript_delta(&eid, &item, &delta.text, spk.as_deref()),
                )?;
                self.confirm(tx)?;
                if let Some(d) = &self.dialog
                    && d.semantic
                    && self.auto_reply
                {
                    d.send(Action::Partial(self.turn_text.clone(), self.tentative))?;
                }
                metrics::partial(self.arrived);
            }
        }
        Ok(())
    }

    fn handle_append(
        &mut self,
        encoded: &str,
        event_id: Option<String>,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        let pcm = match self.audio.decode_b64(encoded) {
            Ok(pcm) => pcm,
            Err(msg) => {
                return self.send_err(
                    tx,
                    ProtoError::invalid("invalid_audio", msg, Some("audio"), event_id),
                );
            }
        };
        let actions = match self.turns.push(&pcm) {
            Ok(actions) => actions,
            Err(e) => return self.send_err(tx, ProtoError::server(e.to_string(), event_id)),
        };
        for action in actions {
            match action {
                VadAction::SpeechStarted {
                    audio_start_ms,
                    prefix,
                } => {
                    if self.dialog.is_some() {
                        self.started = Some(audio_start_ms);
                    } else {
                        let eid = self.next_event();
                        let item = self.current_item.clone();
                        self.send(tx, speech_started(&eid, audio_start_ms, &item))?;
                    }
                    self.push_audio(&prefix, &event_id, tx)?;
                }
                VadAction::Audio(chunk) => {
                    self.push_audio(&chunk, &event_id, tx)?;
                }
                VadAction::Tentative { epoch } => {
                    self.tentative = Some(epoch);
                    if let Some(d) = &self.dialog
                        && self.auto_reply
                        && !self.turn_text.trim().is_empty()
                    {
                        d.send(Action::Partial(self.turn_text.clone(), Some(epoch)))?;
                    }
                }
                VadAction::Reopened => {
                    self.tentative = None;
                    if let Some(d) = &self.dialog {
                        d.send(Action::Resume)?;
                    }
                }
                VadAction::SpeechStopped {
                    audio_end_ms,
                    marks,
                } => {
                    metrics::endpoint(&marks);
                    self.marks = Some(marks);
                    self.tentative = None;
                    if self.started.is_none() {
                        let eid = self.next_event();
                        let item = self.current_item.clone();
                        self.send(tx, speech_stopped(&eid, audio_end_ms, &item))?;
                    }
                    self.handle_commit(None, false, tx)?;
                }
            }
        }
        Ok(())
    }

    fn handle_commit(
        &mut self,
        event_id: Option<String>,
        require_audio: bool,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        let marks = self.marks.take();
        if require_audio {
            let rem = self.audio.flush();
            if !rem.is_empty() {
                self.push_audio(&rem, &event_id, tx)?;
            }
        }
        if require_audio && !self.turn_audio {
            let err = ProtoError::invalid(
                "input_audio_buffer_commit_empty",
                "cannot commit an empty input audio buffer",
                None,
                event_id,
            );
            return self.send_err(tx, err);
        }
        if let Some(diar) = self.diar.as_mut() {
            match diar.flush_turn() {
                Ok(chunks) if !chunks.is_empty() => {
                    if let Some(spk) = dominant_speaker(&chunks, None) {
                        self.current_speaker = Some(spk);
                    }
                    self.turn_diar.extend(chunks);
                }
                Ok(_) => {}
                Err(e) => return self.send_err(tx, ProtoError::server(e.to_string(), event_id)),
            }
        }
        let turn_speaker = if self.state.speaker_diarization {
            dominant_speaker(&self.turn_diar, None).or_else(|| self.current_speaker.clone())
        } else {
            None
        };
        let tail = match self.stream.flush() {
            Ok(d) => d,
            Err(e) => {
                self.reset_turn(true)?;
                return self.send_err(tx, ProtoError::server(e.to_string(), event_id));
            }
        };
        if !tail.text.is_empty() {
            self.turn_text.push_str(&tail.text);
            if self.started.is_some() {
                self.confirm(tx)?;
                if self.started.is_none()
                    && let Some(mark) = marks
                {
                    let eid = self.next_event();
                    self.send(
                        tx,
                        speech_stopped(&eid, mark.last_voiced_ms, &self.current_item),
                    )?;
                }
            }
            let eid = self.next_event();
            let item = self.current_item.clone();
            self.send(
                tx,
                transcript_delta(&eid, &item, &tail.text, turn_speaker.as_deref()),
            )?;
        }
        debug_assert!(tail.is_final);
        let turn_dur = self.turn_samples as f64 / 16_000.0;
        let mut words: Vec<WordTimestamp> = self.stream.turn_words(turn_dur);
        if self.state.speaker_diarization {
            for w in &mut words {
                w.speaker =
                    dominant_speaker(&self.turn_diar, Some((w.start * 1000.0, w.end * 1000.0)))
                        .or_else(|| turn_speaker.clone());
            }
        }
        let transcript = std::mem::take(&mut self.turn_text);
        self.turn_audio = false;
        self.turn_samples = 0;
        self.turn_diar.clear();
        let _ = self.stream.reset();
        if require_audio {
            self.turns.reset_state();
        }
        let confirmed = self.started.take().is_none();
        self.tentative = None;
        if let Some(dialog) = &self.dialog
            && !require_audio
            && !confirmed
        {
            dialog.send(Action::Resume)?;
            return Ok(());
        }
        let (prev, item) = self.advance_item();
        let eid = self.next_event();
        self.send(tx, buffer_committed(&eid, prev.as_deref(), &item))?;
        let eid = self.next_event();
        self.send(
            tx,
            transcript_done(&eid, &item, &transcript, turn_speaker.as_deref(), &words),
        )?;
        metrics::transcribed(marks.map_or(self.arrived, |m| m.endpoint));
        if let Some(dialog) = &self.dialog {
            dialog.send(Action::Transcript {
                text: transcript,
                marks,
                transcribed: Instant::now(),
                respond: confirmed && !require_audio && self.auto_reply,
            })?;
        }
        Ok(())
    }

    fn handle_clear(&mut self, tx: &WsSender) -> std::io::Result<()> {
        if let Some(d) = &self.dialog {
            d.send(Action::Resume)?;
        }
        self.started = None;
        self.tentative = None;
        self.audio.reset();
        self.turns.reset_all();
        self.turn_text.clear();
        self.turn_audio = false;
        self.turn_samples = 0;
        self.turn_diar.clear();
        self.current_speaker = None;
        let _ = self.stream.reset();
        if let Some(diar) = self.diar.as_mut() {
            let _ = diar.reset();
        }
        let eid = self.next_event();
        self.send(tx, buffer_cleared(&eid))
    }
}
