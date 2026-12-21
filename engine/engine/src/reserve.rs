//! Drafter reserve helpers shared by target open paths.

use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_engine_settings::Memory;
use tessera_engine_settings::Settings;
use tessera_run::run::reserve_charge;

/// Peak and ordinary-memory reserve retained for a drafter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftAllowance {
    pub peak: u64,
    pub charge: u64,
}

/// Bytes reserved for the co-resident drafter at peak.
fn drafter_reserve(max_batch_rows: Option<usize>, peak: impl FnOnce(Option<usize>) -> u64) -> u64 {
    let pre = max_batch_rows.is_none().then_some(FAST_MAX_ROWS);
    peak(pre.or(max_batch_rows))
}

/// Peak drafter reserve bytes, zero when memory is off.
pub(crate) fn drafter_allowance(
    settings: &Settings,
    max_batch_rows: Option<usize>,
    peak: impl FnOnce(Option<usize>) -> u64,
) -> u64 {
    if settings.memory == Memory::Off {
        0
    } else {
        drafter_reserve(max_batch_rows, peak)
    }
}

/// Peak and ordinary-memory allowance from target settings.
pub(crate) fn draft_allowance_of(settings: &Settings) -> DraftAllowance {
    if settings.memory == Memory::Off {
        return DraftAllowance::default();
    }
    let peak = settings.memory_reserve;
    let charge = reserve_charge(settings.memory, peak, settings.memory_reserve_attic);
    DraftAllowance { peak, charge }
}

/// Checks a replacement drafter fits peak and ordinary memory.
pub fn check_draft_peak(
    settings: &Settings,
    max_batch_rows: Option<usize>,
    allowance: DraftAllowance,
    attic: u64,
    peak: impl FnOnce(Option<usize>) -> u64,
) -> Result<DraftAllowance, String> {
    if settings.memory == Memory::Off {
        return Ok(DraftAllowance::default());
    }
    let need = drafter_reserve(max_batch_rows, peak);
    let charge = reserve_charge(settings.memory, need, attic);
    if need > allowance.peak {
        return Err(format!(
            "drafter peak {need} exceeds target reserve {}",
            allowance.peak
        ));
    }
    if charge > allowance.charge {
        return Err(format!(
            "drafter ordinary memory {charge} exceeds target reserve {}",
            allowance.charge
        ));
    }
    Ok(DraftAllowance { peak: need, charge })
}

/// Target settings holding the larger reserve.
pub(crate) fn target_settings(
    settings: &Settings,
    reserve: u64,
    held: u64,
    attic: u64,
) -> Settings {
    let mut out = settings.clone();
    let pre = out.memory_reserve;
    let pre_charge = pre.saturating_sub(out.memory_reserve_attic.min(pre));
    let new_charge = reserve.saturating_sub(attic.min(reserve));
    let peak = pre.max(reserve);
    let charge = pre_charge.max(new_charge).min(peak);
    out.memory_reserve = peak;
    out.memory_held = out.memory_held.max(held).min(peak);
    out.memory_reserve_attic = peak.saturating_sub(charge);
    out
}

/// Opens a target under settings derived from a drafter's peak.
pub fn open_target_with_reserve<T>(
    settings: &Settings,
    max_batch_rows: Option<usize>,
    peak: impl FnOnce(Option<usize>) -> u64,
    held: u64,
    attic: u64,
    open_target: impl FnOnce(&Settings) -> Result<T, String>,
) -> Result<(T, DraftAllowance), String> {
    let reserve = drafter_allowance(settings, max_batch_rows, peak);
    let tset = target_settings(settings, reserve, held, attic);
    let target = open_target(&tset)?;
    Ok((target, draft_allowance_of(&tset)))
}
