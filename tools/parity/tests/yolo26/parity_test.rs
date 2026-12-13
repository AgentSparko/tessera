#[test]
fn small_parity() {
    tessera_parity::yolo26::small_parity();
}

#[test]
fn golden_parity() {
    tessera_parity::yolo26::golden_parity();
}

#[test]
fn pose_small() {
    tessera_parity::yolo26::pose_small_parity();
}

#[test]
fn yoloe_small() {
    tessera_parity::yolo26::yoloe_small_parity();
}

#[test]
fn batch_and_static() {
    tessera_parity::yolo26::batch_and_static_parity();
}

mod pose_yoloe {
    #[test]
    fn golden() {
        tessera_parity::yolo26::pose_yoloe_golden();
    }
}
