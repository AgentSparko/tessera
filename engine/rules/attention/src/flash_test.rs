use crate::flash::check_width;

#[test]
fn rejects_zero_width() {
    assert!(check_width(0).is_err());
    assert!(check_width(4).is_ok());
}
