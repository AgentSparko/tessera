//! Direct host PLE and embedding shard helpers for FITQ containers.

use crate::container::{FitqFile, Record};
use std::path::Path;
use tessera_checkpoint::Error;
use tessera_engine::{PleConfig, PleRowFormat, PleShard};

fn int8row_shard(file: &FitqFile, rec: &Record) -> Result<(PleShard, usize), Error> {
    if rec.kind != "int8row" || rec.shape.len() != 2 {
        return Err(Error::Format(format!(
            "{}: expected 2D int8row table",
            rec.name
        )));
    }
    let u8_part = rec
        .parts
        .get("u8")
        .ok_or_else(|| Error::Format(format!("{}: missing u8 part", rec.name)))?;
    let sc_part = rec
        .parts
        .get("scale")
        .ok_or_else(|| Error::Format(format!("{}: missing scale part", rec.name)))?;
    let mut shard = PleShard::new(
        file.path.clone(),
        file.payload_base + u8_part.offset,
        rec.shape[0] as u64,
    );
    shard.file = Some(file.file.clone());
    shard.scale_offset = Some(file.payload_base + sc_part.offset);
    Ok((shard, rec.shape[1]))
}

/// Returns direct PLE shards for `<base>.ngram_embedding` in a FITQ file.
pub fn ple_tables(
    dir: &Path,
    base: &str,
) -> Result<Option<(Vec<PleShard>, PleRowFormat, usize)>, Error> {
    if !crate::is_release(dir) {
        return Ok(None);
    }
    let file = FitqFile::open(dir)?;
    let prefix = format!("{base}.ngram_embedding.shard_");
    let mut found: Vec<(usize, &Record)> = Vec::new();
    for (name, rec) in &file.records {
        if let Some(mid) = name
            .strip_prefix(&prefix)
            .and_then(|s| s.strip_suffix(".weight"))
            && !mid.is_empty()
            && mid.bytes().all(|b| b.is_ascii_digit())
            && let Ok(idx) = mid.parse::<usize>()
        {
            found.push((idx, rec));
        }
    }
    if found.is_empty() {
        let single = format!("{base}.ngram_embedding.weight");
        let Some(rec) = file.records.get(&single) else {
            return Ok(None);
        };
        let (shard, dim) = int8row_shard(&file, rec)?;
        return Ok(Some((vec![shard], PleRowFormat::FitqInt8Row, dim)));
    }
    found.sort_by_key(|&(i, _)| i);
    let mut shards = Vec::with_capacity(found.len());
    let mut dim = 0usize;
    for (_, rec) in found {
        let (shard, d) = int8row_shard(&file, rec)?;
        if dim != 0 && d != dim {
            return Err(Error::Format(format!("{}: PLE dim mismatch", rec.name)));
        }
        dim = d;
        shards.push(shard);
    }
    Ok(Some((shards, PleRowFormat::FitqInt8Row, dim)))
}

/// Returns a direct host-embedding `PleConfig` for an `int8row` embedding.
pub fn host_embed(dir: &Path, want: Option<[usize; 2]>) -> Result<Option<PleConfig>, Error> {
    if !crate::is_release(dir) {
        return Ok(None);
    }
    let file = FitqFile::open(dir)?;
    let Some(rec) = file.records.get(&file.names.embedding) else {
        return Ok(None);
    };
    if rec.kind != "int8row" || rec.shape.len() != 2 {
        return Ok(None);
    }
    if let Some([v, h]) = want
        && rec.shape != [v, h]
    {
        return Ok(None);
    }
    let (shard, dim) = int8row_shard(&file, rec)?;
    let mut cfg = PleConfig::direct(
        file.path.clone(),
        shard.data_offset,
        PleRowFormat::FitqInt8Row,
        rec.shape[0],
        dim,
        256,
    );
    cfg.tables[0].shards[0] = shard;
    Ok(Some(cfg))
}
