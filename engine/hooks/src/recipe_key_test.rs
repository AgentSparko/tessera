use crate::recipe_key::recipe_words;
use std::collections::BTreeMap;
use std::sync::Arc;
use tessera_graph::Graph;
use tessera_lower::Recipe;

fn with_align(items: &[(&str, [usize; 2])]) -> Vec<u32> {
    let mut recipe = Recipe::default();
    let map: BTreeMap<String, [usize; 2]> = items
        .iter()
        .map(|(path, align)| ((*path).to_string(), *align))
        .collect();
    recipe.pins.share_align = Arc::new(map);
    recipe_words(&recipe, &Graph::new(vec![])).unwrap()
}

#[test]
fn key_share_align() {
    let empty = with_align(&[]);
    let one = with_align(&[("w", [16, 128])]);
    assert_ne!(empty, one);
    assert_eq!(one, with_align(&[("w", [16, 128])]));
    assert_ne!(one, with_align(&[("w", [32, 128])]));
    assert_ne!(one, with_align(&[("w", [16, 64])]));
    assert_ne!(one, with_align(&[("x", [16, 128])]));
}
