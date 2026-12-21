use crate::kernels::Load;

#[test]
fn builds_wait_memory() {
    let mut load = Load::default();
    assert!(load.admit(10));
    // The running build took 6 bytes. The next needs 6.
    assert!(!load.admit(4));
    load.leave(10);
    assert!(load.admit(10));
    assert!(load.admit(6));
    assert!(!load.admit(5));
}
