//! Measures weight name rules over a header-only checkpoint corpus.

use tessera_weightmap::{Failure, cover, fetch, matcher, names, parse};

const USAGE: &str = "usage: [--corpus dir] [--workers n] [--fetches n] [--limit secs] \
    [--only file] [--repo name] [--debug] \
    fetch | cover <work dir> | names <report.json> | match <out.json>";

fn main() -> Result<(), Failure> {
    let args = parse(std::env::args().skip(1).collect())?;
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["fetch"] => fetch::run(),
        ["cover", work] => cover::run(work.as_ref()),
        ["cover-one", dir] => cover::one(dir.as_ref()),
        ["names", report] => names::run(report.as_ref()),
        ["match", out] => matcher::compare(out.as_ref()),
        _ => Err(USAGE.into()),
    }
}
