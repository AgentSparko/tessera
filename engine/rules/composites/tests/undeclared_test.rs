use tessera_composites::{Want, undeclared};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, EntryKind, Graph, Role, TensorType};
use tessera_trace::{Act, Model, Port};

const WANT: Want = Want {
    rule: "rule",
    name: "soft",
    inputs: &["x"],
    outputs: &["y"],
    values: &[],
    counts: &[],
    taps: &[],
    bodies: &[],
    source: Some("odd"),
};

/// One activation, named `soft` when `named`.
fn graph(named: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8)]);
    let ty = TensorType::new([Rows], DType::F32);
    let role = Role::Logits;
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
    let body = || ([x.act(Act::Silu)], vec![]);
    let [y] = match named {
        true => m.named("soft", &[("x", &x)], ["y"], body),
        false => body().0,
    };
    m.finish([(role, &y)])
}

/// A sourced want needs its trace, outside the releases.
#[test]
fn sourced_wants() {
    let (with, bare) = (graph(true), graph(false));
    let body = with
        .regions
        .iter()
        .find_map(|r| Some(r.named.as_ref()?.body));
    let bodies: &'static [u64] = vec![body.expect("a named region")].leak();
    let sourced = Want { bodies, ..WANT };
    let plain = Want {
        source: None,
        ..sourced
    };
    for (want, release, source, end) in [
        (&plain, &with, ("odd", &bare), None),
        (&plain, &bare, ("odd", &with), Some("composite `soft`")),
        (&sourced, &bare, ("odd", &with), None),
        (&sourced, &with, ("odd", &with), Some("remove source `odd`")),
        (&sourced, &bare, ("even", &with), Some("no model registers")),
        (&sourced, &bare, ("odd", &bare), Some("composite `soft`")),
    ] {
        let lost = undeclared(want, &[release], &[source]);
        assert_eq!(lost.is_some(), end.is_some(), "{lost:?}");
        assert!(lost.unwrap_or_default().ends_with(end.unwrap_or_default()));
    }
}

#[test]
fn dflash_bounds_reject() {
    use tessera_composites::dflash_bridge::{
        check_bridge_bounds as ok, max_grid_x as mg, max_width as mw,
    };
    for th in [32, 128, 1024] {
        assert!(!ok(1, 0, th, &[1]) && !ok(1, 6, th, &[1]) && !ok(1, 0xffff_ffe0, th, &[1]));
        assert!(!ok(1, mw(th) + 1, th, &[1]) && !ok(0, 128, th, &[1]));
        assert!(!ok(mg(th) + 1, 128, th, &[1]) && !ok(1, 128, th, &[u32::MAX as usize + 1]));
        assert!(ok(1, mw(th) & !3, th, &[u32::MAX as usize]) && ok(mg(th), 128, th, &[1]));
    }
    assert!(!ok(1, 128, 0, &[1]) && !ok(1, 128, 33, &[1]) && !ok(1, 128, 1056, &[1]));
}
