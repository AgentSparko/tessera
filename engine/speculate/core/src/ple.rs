//! Host `Role::Ple` rows and TP agreement on PLE modes.

use tessera_engine_comm::Transport;
use tessera_engine_hooks::{Error, PleRowFormat, PleStore};
use tessera_graph::DimName::Vocab;
use tessera_graph::{Bf16, E4M3, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::Device;
use tessera_lower::form::writable;
use tessera_run::Error as RunError;

/// Host `Role::Ple` activation rounding mode matching device `Gather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleRound {
    None,
    Bf16Hw,
    Bf16Cuda,
    Bf16Soft,
    Fp8Hw,
    Fp8Soft,
}

fn ple_shape(graph: &Graph) -> Result<Option<(usize, usize)>, Error> {
    let Some(port) = graph.entries[0].inputs.iter().find(|p| p.role == Role::Ple) else {
        return Ok(None);
    };
    let hidden = port
        .ty
        .shape
        .0
        .last()
        .and_then(|d| d.value(&graph.dims, &|_| None));
    let vocab = graph
        .dims
        .iter()
        .find(|d| d.name == Vocab)
        .map(|d| d.size.max());
    Ok(Some((
        vocab.ok_or(Error::Taps)? as usize,
        hidden.ok_or(Error::Taps)? as usize,
    )))
}

fn validate_ple(
    want: Option<(usize, usize)>,
    tp_attached: bool,
    store: &mut PleStore,
) -> Result<(), Error> {
    let bad = |msg: String| Error::Ple(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg));
    if tp_attached {
        return Err(bad("dflash TP PLE store cannot be replaced".into()));
    }
    let Some((wv, wh)) = want else {
        return Err(Error::Port {
            entry: 0,
            role: Role::Ple,
        });
    };
    let Some((v, h, _)) = store.direct_spec() else {
        return Err(bad(
            "dflash requires an unmapped single direct PLE table".into()
        ));
    };
    if v != wv || h != wh {
        return Err(bad(format!(
            "dflash PLE shape [{v}, {h}] does not match [{wv}, {wh}]"
        )));
    }
    store.check_extent()?;
    Ok(())
}

/// Resolves the `head`-scope gather output rounding mode once on open.
fn ple_round(device: &Device) -> PleRound {
    let act = writable(device.pins.at("head").activations).name();
    let backend = device.platform.backend.as_str();
    let sm = device
        .platform
        .arch
        .strip_prefix("sm_")
        .and_then(|s| s.parse::<u32>().ok());
    match act {
        "bf16" => match backend {
            "host" => PleRound::Bf16Hw,
            "metal" if device.platform.limits.msl_bfloat => PleRound::Bf16Hw,
            "cuda" if sm.is_some_and(|v| v >= 80) => PleRound::Bf16Cuda,
            _ => PleRound::Bf16Soft,
        },
        "fp8" => match backend {
            "host" => PleRound::Fp8Hw,
            "cuda" if sm.is_some_and(|v| v >= 89) => PleRound::Fp8Hw,
            _ => PleRound::Fp8Soft,
        },
        _ => PleRound::None,
    }
}

/// Rounds host `Role::Ple` floats to match device gather output form.
pub fn round_ple(ple: Tensor, fmt: PleRowFormat, mode: PleRound) -> Tensor {
    if mode == PleRound::None || (mode == PleRound::Bf16Soft && fmt == PleRowFormat::Bf16) {
        return ple;
    }
    let Ok(src) = ple.floats() else { return ple };
    if fmt == PleRowFormat::Bf16
        && matches!(mode, PleRound::Bf16Hw | PleRound::Bf16Cuda)
        && !src.iter().any(|v| v.is_nan())
    {
        return ple;
    }
    let mut out = Vec::with_capacity(src.len());
    for &v in src {
        let r = match mode {
            PleRound::Bf16Hw => f32::from(Bf16::from(v)),
            PleRound::Bf16Cuda => f32::from(if v.is_nan() {
                Bf16(0x7fff)
            } else {
                Bf16::from(v)
            }),
            PleRound::Bf16Soft => {
                let b = v.to_bits();
                f32::from(Bf16(
                    (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16,
                ))
            }
            PleRound::Fp8Hw => f32::from(E4M3::from(v)),
            PleRound::Fp8Soft => {
                let b = E4M3::from(v).0;
                if (b & 0x7f) == 0x7f {
                    if b & 0x80 != 0 { -480.0 } else { 480.0 }
                } else {
                    f32::from(E4M3(b))
                }
            }
            PleRound::None => return ple,
        };
        out.push(r);
    }
    Tensor::f32(ple.shape, out)
}

const PLE_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

fn ple_slot(row: u64, mask: usize) -> usize {
    (row.wrapping_mul(PLE_HASH) as usize) & mask
}

fn ple_all_cached(tags: &[u64], vocab: usize, tokens: &[u32]) -> bool {
    !tags.is_empty()
        && tokens.iter().all(|&t| {
            let id = u64::from(t);
            id >= vocab as u64 || tags[ple_slot(id, tags.len() - 1)] == id
        })
}

fn ple_mark_cached(
    (tags, seen, epoch): (&mut Vec<u64>, &mut Vec<u32>, &mut u32),
    (cache_len, vocab): (usize, usize),
    tokens: &[u32],
) {
    if tags.len() != cache_len {
        *tags = vec![u64::MAX; cache_len];
        *seen = vec![0; cache_len];
        *epoch = 0;
    }
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen.fill(0);
        *epoch = 1;
    }
    let mask = cache_len - 1;
    for &t in tokens {
        let id = u64::from(t);
        if id >= vocab as u64 {
            continue;
        }
        let slot = ple_slot(id, mask);
        if seen[slot] != *epoch {
            (seen[slot], tags[slot]) = (*epoch, id);
        } else if tags[slot] != id {
            tags[slot] = u64::MAX;
        }
    }
}

/// Verifies TP ranks agree on PLE, TTT, and beam modes.
pub fn agree_ple_mode(
    comm: Option<&mut Box<dyn Transport>>,
    has_ple: bool,
    ttt_tag: [u8; 8],
    beam_tag: [u8; 8],
) -> Result<(), Error> {
    let Some(comm) = comm else { return Ok(()) };
    let mut mine = [0u8; 17];
    mine[0] = u8::from(has_ple);
    mine[1..9].copy_from_slice(&ttt_tag);
    mine[9..17].copy_from_slice(&beam_tag);
    let votes = comm.exchange(&mine).map_err(RunError::from)?;
    votes
        .iter()
        .all(|v| v.as_slice() == mine)
        .then_some(())
        .ok_or_else(|| RunError::OutputsDisagree.into())
}

fn agree_ple(
    comm: Option<&mut Box<dyn Transport>>,
    cache_len: usize,
    res: Result<Tensor, Error>,
) -> Result<Tensor, Error> {
    let Some(comm) = comm else { return res };
    let mut msg = [0u8; 9];
    msg[0] = u8::from(res.is_ok());
    msg[1..].copy_from_slice(&(cache_len as u64).to_le_bytes());
    let votes = comm.exchange(&msg).map_err(RunError::from)?;
    if votes
        .iter()
        .all(|v| v.len() == 9 && v[0] == 1 && v[1..] == msg[1..])
        && cache_len > 0
    {
        res
    } else {
        Err(res
            .err()
            .unwrap_or_else(|| RunError::OutputsDisagree.into()))
    }
}

/// Host `Role::Ple` state attached to a `Drafter`.
pub struct PleState {
    shape: Option<(usize, usize)>,
    round: PleRound,
    store: Option<PleStore>,
    guard: Option<tessera_run::sizer::PleGuard>,
    tags: Vec<u64>,
    seen: Vec<u32>,
    epoch: u32,
}

impl PleState {
    pub fn new(graph: &Graph, device: &Device) -> Result<Self, Error> {
        Ok(Self {
            shape: ple_shape(graph)?,
            round: ple_round(device),
            store: None,
            guard: None,
            tags: Vec::new(),
            seen: Vec::new(),
            epoch: 0,
        })
    }

    pub fn active(&self) -> bool {
        self.shape.is_some()
    }

    pub fn attach(&mut self, mut store: PleStore, ranked: bool) -> Result<(), Error> {
        validate_ple(self.shape, ranked && self.store.is_some(), &mut store)?;
        self.guard = None;
        if tessera_run::sizer::counting() {
            self.guard = tessera_run::sizer::track_ple(store.host_bytes());
        }
        self.tags.clear();
        self.seen.clear();
        self.epoch = 0;
        self.store = Some(store);
        Ok(())
    }

    pub fn fill(
        &mut self,
        comm: Option<&mut Box<dyn Transport>>,
        tokens: &[u32],
        filled: usize,
    ) -> Result<Option<Tensor>, Error> {
        let Some((vocab, _)) = self.shape else {
            return Ok(None);
        };
        let warm = comm.is_some() && ple_all_cached(&self.tags, vocab, tokens);
        let (cache_len, res) = match self.store.as_mut() {
            Some(store) => {
                let fmt = store.direct_spec().map_or(PleRowFormat::F32, |(_, _, f)| f);
                let out = store
                    .fill_tokens(tokens, filled)
                    .map(|t| round_ple(t, fmt, self.round))
                    .map_err(Error::from);
                (store.cache_len(), out)
            }
            None => (
                0,
                Err(Error::Port {
                    entry: 0,
                    role: Role::Ple,
                }),
            ),
        };
        if warm {
            return res.map(Some);
        }
        let has_comm = comm.is_some();
        let out = agree_ple(comm, cache_len, res).inspect_err(|_| self.tags.clear())?;
        if has_comm {
            ple_mark_cached(
                (&mut self.tags, &mut self.seen, &mut self.epoch),
                (cache_len, vocab),
                tokens,
            );
        }
        Ok(Some(out))
    }
}
