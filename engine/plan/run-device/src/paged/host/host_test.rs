use super::host_layout;
use tessera_lower::{KeptInfo, Plan, Slot};

fn plan() -> Plan {
    Plan {
        kept: vec![(0, Slot::floats(0, 1))],
        kept_info: vec![KeptInfo {
            slots: 1,
            context: 2,
            width: 1,
            page_rows: 1,
            interleaved: false,
            sparse: false,
            replicated: true,
        }],
        ..Plan::default()
    }
}

#[test]
fn rejects_layout_overflow() {
    let p = plan();
    assert!(host_layout(&p, usize::MAX, 1).is_none());
    assert!(host_layout(&p, usize::MAX / 4, 1).is_none());
    assert!(host_layout(&p, 2, 1).is_some());

    let mut two = p;
    two.kept.push((1, Slot::floats(1, 1)));
    let info = two.kept_info[0];
    two.kept_info.push(info);
    assert!(host_layout(&two, usize::MAX / 8, 1).is_none());
}
