use super::*;

const fn entry<M>(keys: &'static [&'static str], mode: M, value: u32) -> Entry<M, u32> {
    Entry { keys, mode, value }
}

#[test]
fn selection_and_faults() {
    static NAMED: [Entry<ByName, u32>; 3] = [
        entry(&["a", "b"], ByName, 1),
        entry(&["c"], ByName, 2),
        entry(&["d", "b"], ByName, 3),
    ];
    assert_eq!(by_name(&NAMED, "a"), Ok(&1));
    let twice = by_name(&NAMED, "b").unwrap_err();
    assert_eq!(twice.to_string(), "`b` is registered 2 times");
    let missing = by_name(&NAMED, "e").unwrap_err();
    assert!(missing.to_string().ends_with("Known: a, b, b, c, d"));
    assert_eq!(entry_faults(&NAMED), ["`b` is registered twice"]);

    static FOUND: [Entry<Detect, u32>; 2] = [entry(&["x"], Detect, 1), entry(&["y"], Detect, 2)];
    let pick = |least| detect::<_, Fault>(&FOUND, |v| Ok(*v >= least));
    assert_eq!(pick(2), Ok(&2));
    let found = vec!["x", "y"];
    assert_eq!(pick(1), Err(Fault::Several { found }));

    static RANKED: [Entry<Ordered, u32>; 3] = [
        entry(&["late"], Ordered(2), 1),
        entry(&["early"], Ordered(1), 2),
        entry(&["tied"], Ordered(2), 3),
    ];
    assert_eq!(ordered(&RANKED, |v| Some(*v)), Ok(2));
    assert_eq!(entry_faults(&RANKED), ["`late` and `tied` share rank 2"]);
}

adopt! {
    static TIED: Ordered<(u8, &'static str)>, key |v| v.1, rank |v| v.0;
}

scatter! {
    #[scatter(TIED)]
    static FIRST: (u8, &str) = (1, "a");
}

scatter! {
    #[scatter(TIED)]
    static SECOND: (u8, &str) = (1, "a");
}

#[test]
fn adopted_faults() {
    let tied = REGISTRIES.iter().find(|r| r.name == "TIED").unwrap();
    let faults = ["`a` is registered twice", "`a` and `a` share rank 1"];
    assert_eq!((tied.faults)(), faults);
}
