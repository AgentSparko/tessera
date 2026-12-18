use crate::loader::{Entry, find_entry};
use crate::magnet::{find_entry_by_magnet, magnets_match};
use serde_json::json;

#[test]
fn p2p_catalog() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let v2 = "12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let b32 = "AERUKZ4JVPG66AJDIVTYTK6N54ASGRLH";
    let m_a = format!("magnet:?xt=urn:btmh:{v2}&dn=a&tr=https%3A%2F%2Fa.example");
    let m_b = format!("magnet:?dn=b&xt=urn:btmh:{}", v2.to_ascii_uppercase());
    let m_v1 = format!("magnet:?xt=urn:btih:{commit}&dn=v1");
    let m_b32 = format!("magnet:?xt=urn:btih:{b32}&dn=v1-b");
    let m_hyb = format!("magnet:?xt=urn:btih:{commit}&xt=urn:btmh:{v2}");
    assert!(magnets_match(&m_a, &m_b) && magnets_match(&m_v1, &m_b32));
    assert!(magnets_match(&m_hyb, &m_a) && magnets_match(&m_hyb, &m_b32));
    assert!(!magnets_match(&m_a, "magnet:?xt=urn:btmh:1220ff"));

    let entries: Vec<Entry> = serde_json::from_value(json!([
        {"name": "no-type", "revision": "main", "source": {"repo": "org/untyped"}},
        {"name": "dual", "revision": "main", "source": {"repo": "org/dual", "magnet": m_a}},
        {"name": "p2p-only", "revision": "v1", "source": {"type": "p2p", "magnet": m_b}},
        {"name": "p2p-v1", "revision": "", "source": {"type": "p2p", "magnet": m_v1}}
    ]))
    .unwrap();
    let hit = |r, m| find_entry(&entries, (r, commit), m).unwrap();
    let mhit = |m, r, f| find_entry_by_magnet(&entries, m, r, f);
    let p = |a: &str, b: Option<&str>| (a.to_string(), b.map(str::to_string));
    assert_eq!(hit("org/untyped", None), p("no-type", Some("main")));
    assert_eq!(hit("org/dual", None), p("dual", Some("main")));
    assert_eq!(
        mhit(&m_a, Some("v1"), None).unwrap(),
        p("p2p-only", Some("v1"))
    );
    assert_eq!(mhit(&m_b32, None, None).unwrap(), p("p2p-v1", None));
    let miss = "magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    assert_eq!(mhit(miss, None, Some("p2p-v1")).unwrap(), p("p2p-v1", None));
    assert!(mhit(&m_a, Some("v99"), None).is_err());
}
