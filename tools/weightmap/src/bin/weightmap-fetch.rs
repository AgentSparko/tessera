//! The fetch step alone, to copy to another machine.

fn main() -> Result<(), tessera_weightmap::Failure> {
    tessera_weightmap::parse(std::env::args().skip(1).collect())?;
    tessera_weightmap::fetch::run()
}
