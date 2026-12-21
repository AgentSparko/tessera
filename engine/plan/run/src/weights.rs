//! Helpers for validating and uploading packed or split weights.

use crate::Error;
use crate::run::Run;
use std::borrow::Cow;
use tessera_lower::form::Load;
use tessera_lower::{Loaded, Share, Slot};

/// Whether `slot` accepts a 1-expert-at-a-time `mxfp4 -> mxfp4p` upload.
pub(crate) fn is_mxfp4p_upload(src: &dyn Load, slot: Slot) -> bool {
    let (axes, dims) = slot.axes();
    src.name() == "mxfp4" && slot.form.name() == "mxfp4p" && dims == 3 && axes[2].is_multiple_of(32)
}

/// Repacks and uploads 3D `mxfp4` weights as `mxfp4p`.
pub(crate) fn upload_mxfp4p<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    slot: Slot,
    bytes: &[u8],
) -> Result<(), Error> {
    let (axes, _) = slot.axes();
    let (experts, rows, cols) = (axes[0], axes[1], axes[2]);
    let eb = tessera_mem::mxfp4p::expert_bytes(rows, cols);
    if bytes.len() != experts * eb {
        return Err(Error::WeightSize {
            weight,
            form: "mxfp4p",
        });
    }
    let mut scratch = vec![0u8; eb];
    for e in 0..experts {
        let off = e * eb;
        tessera_mem::mxfp4p::repack_expert(&bytes[off..off + eb], &mut scratch, rows, cols);
        r.held_mut().upload_at(slot, off, &scratch)?;
    }
    Ok(())
}

/// Whether `slot`'s form can pack from another form.
pub(crate) fn can_pack_slot(slot: Slot) -> bool {
    if slot.form.packs() {
        return true;
    }
    if crate::held::is_var_weight(slot.form.name()) {
        let (axes, dims) = slot.axes();
        return dims == 2 && axes[1].is_multiple_of(tessera_mem::ec_mxfp8::CHUNK);
    }
    false
}

/// Packs `bytes` into `slot`'s form, losslessly from `mxfp8`.
pub(crate) fn pack_slot_from(form: &dyn Load, bytes: &[u8], slot: Slot) -> Vec<u8> {
    let (axes, dims) = slot.axes();
    if form.name() == "mxfp8" && crate::held::is_var_weight(slot.form.name()) && dims == 2 {
        return tessera_mem::ec_mxfp8::pack_mxfp8(bytes, axes[0], axes[1]);
    }
    let floats = form.unpack_all(bytes);
    slot.form.pack_shape(&axes[..dims], &floats)
}

/// Whether `bytes` match `slot`'s form and packed shape.
pub(crate) fn fits_slot(form: &dyn Load, slot: Slot, bytes: &[u8]) -> bool {
    let (axes, dims) = slot.axes();
    form.fits_shape(&axes[..dims], bytes)
}

/// Whether `bytes` match the whole unsliced weight for `slot`.
pub(crate) fn fits_whole(form: &dyn Load, slot: Slot, share: Share, bytes: &[u8]) -> bool {
    share
        .whole_axes(slot)
        .is_some_and(|(axes, dims)| form.fits_shape(&axes[..dims], bytes))
}

/// Uploads whole bytes into staged alternate-plan slots for `weight`.
pub(crate) fn load_extra_packed<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
) -> Result<(), Error> {
    let extra: Vec<Loaded> = (r.base().extra_weights.iter())
        .filter(|l| l.weight == weight)
        .copied()
        .collect();
    if extra.is_empty() {
        return Ok(());
    }
    if extra.iter().any(|l| l.part.is_some()) {
        let what = |why: &'static str| Error::WeightParts {
            weight,
            form: form.name(),
            why,
        };
        let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
        for l in extra {
            let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
            let into = l.slot.form;
            let data = match l.share {
                Some(share) if !fits_slot(into, l.slot, &split[at]) => Cow::Owned(
                    share
                        .slice(into, &split[at], l.slot.len)
                        .ok_or_else(|| what("an uneven cut"))?,
                ),
                _ => Cow::Borrowed(&*split[at]),
            };
            if !fits_slot(into, l.slot, &data) {
                let form = into.name();
                return Err(Error::WeightSize { weight, form });
            }
            r.held_mut().upload_held(weight, l.part, l.bytes(), &data)?;
        }
        return Ok(());
    }
    for l in extra {
        let slot = l.slot;
        let same = slot.form.name() == form.name();
        if !same && !can_pack_slot(slot) {
            let (form, into) = (form.name(), slot.form.name());
            return Err(Error::WeightInto { weight, form, into });
        }
        if same {
            if !fits_slot(form, slot, bytes) || bytes.len() > l.bytes() {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            r.upload_held_weight(weight, None, slot, l.bytes(), bytes)?;
            continue;
        }
        let packed = if crate::held::is_var_weight(slot.form.name()) {
            if !fits_slot(form, slot, bytes) {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            pack_slot_from(form, bytes, slot)
        } else {
            let floats = form.unpack_all(bytes);
            if floats.len() != slot.len {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            let (axes, dims) = slot.axes();
            slot.form.pack_shape(&axes[..dims], &floats)
        };
        if packed.len() > l.bytes() {
            let form = slot.form.name();
            return Err(Error::WeightSize { weight, form });
        }
        r.upload_held_weight(weight, None, slot, l.bytes(), &packed)?;
    }
    Ok(())
}

/// A file stored whole, split into its parts' slots.
pub(crate) fn parts<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
    loaded: &[Loaded],
) -> Result<(), Error> {
    let what = |why: &'static str| Error::WeightParts {
        weight,
        form: form.name(),
        why,
    };
    let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
    for l in loaded {
        let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
        let into = l.slot.form;
        let data = match l.share {
            Some(share) if !fits_slot(into, l.slot, &split[at]) => Cow::Owned(
                share
                    .slice(into, &split[at], l.slot.len)
                    .ok_or_else(|| what("an uneven cut"))?,
            ),
            _ => Cow::Borrowed(&*split[at]),
        };
        if !fits_slot(into, l.slot, &data) {
            let form = into.name();
            return Err(Error::WeightSize { weight, form });
        }
        r.held_mut().upload(l.slot, &data)?;
    }
    Ok(())
}

/// A split the form cannot cut, decoded before the cut.
pub(crate) fn unpacked<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &dyn Load,
    bytes: &[u8],
    share: Share,
) -> Result<(), Error> {
    let all = form.unpack_all(bytes);
    let step = (share.whole * share.inner).max(1);
    let part_tensor;
    let part = if let Some([first0, count0, whole0]) = share.outer_axis {
        let per0 = all.len() / whole0.max(1);
        let outer_mid = per0 / step;
        let floats =
            tessera_mem::Tensor::f32(vec![whole0, outer_mid, share.whole, share.inner], all);
        part_tensor = floats;
        part_tensor
            .view()
            .slice(0, first0, count0)
            .slice(2, share.first, share.count)
    } else {
        let outer = all.len() / step;
        part_tensor = tessera_mem::Tensor::f32(vec![outer, share.whole, share.inner], all);
        part_tensor.view().slice(1, share.first, share.count)
    };
    let slots: Vec<Slot> = r
        .plan()
        .weights
        .iter()
        .filter(|l| l.weight == weight)
        .map(|l| l.slot)
        .collect();
    for slot in slots {
        if !can_pack_slot(slot) {
            return Err(Error::WeightSplit {
                weight,
                form: form.name(),
                axis: share.axis,
            });
        }
        if crate::held::is_var_weight(slot.form.name()) {
            let (axes, dims) = slot.axes();
            let packed = slot.form.pack_shape(&axes[..dims], &part.to_f32()?);
            r.upload_weight(weight, slot, &packed)?;
        } else {
            r.write(slot, part.clone())?;
        }
    }
    Ok(())
}
