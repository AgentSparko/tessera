use super::wire_count;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::Error;

#[test]
fn wire_count_bounds() {
    let mut w = Writer(Vec::new());
    w.u32(u32::MAX);
    let mut r = Reader(&w.0);
    assert!(matches!(wire_count(&mut r, 32), Err(Error::Wire)));

    let mut w = Writer(Vec::new());
    w.u32(1);
    w.0.resize(36, 0);
    let mut r = Reader(&w.0);
    assert!(matches!(wire_count(&mut r, 32), Ok(1)));
}
