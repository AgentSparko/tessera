//! NVMe spill and reload for bounded-KV shadow merged pools.

use crate::bounded_compact::{HeadPool, MergeScratch};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

const POOL_MAGIC: &[u8; 4] = b"TBKP";

fn write_f32s(w: &mut impl Write, data: &[f32]) -> std::io::Result<()> {
    w.write_all(&(data.len() as u32).to_le_bytes())?;
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32s(r: &mut impl Read, dst: &mut Vec<f32>) -> std::io::Result<()> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    let n = u32::from_le_bytes(b) as usize;
    let bytes = n.checked_mul(4).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "pool float length overflow",
        )
    })?;
    // Read bounded size without preallocating untrusted length.
    let mut raw = Vec::new();
    let mut limited = r.take(bytes as u64);
    limited.read_to_end(&mut raw)?;
    if raw.len() != bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated pool float array",
        ));
    }
    dst.clear();
    dst.reserve(n);
    for c in raw.as_chunks::<4>().0 {
        dst.push(f32::from_le_bytes(*c));
    }
    Ok(())
}

pub(crate) fn save_slot_pools(path: &Path, pools: &[Vec<HeadPool>]) -> std::io::Result<()> {
    let mut opts = OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let mut f = opts.create(true).truncate(true).write(true).open(path)?;
    f.write_all(POOL_MAGIC)?;
    f.write_all(&(pools.len() as u32).to_le_bytes())?;
    for layer in pools {
        f.write_all(&(layer.len() as u32).to_le_bytes())?;
        for hp in layer {
            write_f32s(&mut f, &hp.keys)?;
            write_f32s(&mut f, &hp.vals)?;
            write_f32s(&mut f, &hp.weight)?;
            write_f32s(&mut f, &hp.pos_true)?;
            write_f32s(&mut f, &hp.scratch.norms)?;
            write_f32s(&mut f, &hp.scratch.unit_k)?;
            let dlen = hp.scratch.dirty.len() as u32;
            f.write_all(&dlen.to_le_bytes())?;
            let flags: Vec<u8> = hp.scratch.dirty.iter().map(|&b| u8::from(b)).collect();
            f.write_all(&flags)?;
        }
    }
    f.flush()
}

pub(crate) fn load_slot_pools(path: &Path, pools: &mut [Vec<HeadPool>]) -> std::io::Result<()> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr)?;
    if &hdr[..4] != POOL_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid pool magic",
        ));
    }
    let layers = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if layers != pools.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "pool layer mismatch",
        ));
    }
    for layer in pools {
        let mut lb = [0u8; 4];
        f.read_exact(&mut lb)?;
        if u32::from_le_bytes(lb) as usize != layer.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pool head mismatch",
            ));
        }
        for hp in layer {
            read_f32s(&mut f, &mut hp.keys)?;
            read_f32s(&mut f, &mut hp.vals)?;
            read_f32s(&mut f, &mut hp.weight)?;
            read_f32s(&mut f, &mut hp.pos_true)?;
            read_f32s(&mut f, &mut hp.scratch.norms)?;
            read_f32s(&mut f, &mut hp.scratch.unit_k)?;
            let mut db = [0u8; 4];
            f.read_exact(&mut db)?;
            let n = u32::from_le_bytes(db) as usize;
            let mut flags = Vec::new();
            let mut limited = (&f).take(n as u64);
            limited.read_to_end(&mut flags)?;
            if flags.len() != n {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "truncated pool flags",
                ));
            }
            hp.scratch.dirty = flags.into_iter().map(|v| v != 0).collect();
            hp.norms_ready = !hp.scratch.norms.is_empty();
        }
    }
    Ok(())
}

pub(crate) fn release_slot_pools(pools: &mut [Vec<HeadPool>]) {
    for layer in pools {
        for hp in layer {
            hp.keys = Vec::new();
            hp.vals = Vec::new();
            hp.scratch = MergeScratch::default();
            hp.norms_ready = false;
        }
    }
}
