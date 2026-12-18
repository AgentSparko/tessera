//! Cache tests and a shared Scale/Add test device.

use crate::kernels::{Map, MapStage};
use crate::{Device, Draft, Propose, Rule, T, Term, Tree};
use tessera_graph::Stage;

struct ScaleAdd;

impl Propose for ScaleAdd {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let node = tree.node(at);
        let stage = match node.term {
            Term::Stage(Stage::Scale(s)) => MapStage::Scale(s),
            Term::Stage(Stage::Add) => MapStage::Add,
            _ => return None,
        };
        Some(vec![Draft::new(
            Map::plain(vec![stage]),
            node.args.iter().copied(),
            tree.elements(at),
        )])
    }
}

static SCALE_ADD: Rule = Rule {
    name: "test_scale_add_map",
    propose: &ScaleAdd,
    module: "test_rules",
};

/// The default device plus the `Scale`/`Add` map rule.
pub fn scale_add_device() -> Device {
    Device::default().adding(&SCALE_ADD)
}

#[cfg(test)]
mod tests {
    use super::scale_add_device;
    use crate::assign::scratch_bytes;
    use crate::cache::Cache;
    use crate::{Wants, assign, schedule, select};
    use std::sync::Arc;
    use tessera_graph::DimName::{Context, Rows, Segments};
    use tessera_testkit::graphs::scale_add_chain;

    #[test]
    fn cache_evicts_by_steps() {
        let (g, dev) = (scale_add_chain(3), scale_add_device());
        let get = |cache: &mut Cache, n| {
            cache
                .wanting_shared(&g, 0, Wants::ALL, &[(Rows, n)], &[], &dev)
                .unwrap()
                .0
        };
        let per_plan = get(&mut Cache::default(), 1).steps.len();
        assert!(per_plan > 0);
        // Budget holds at most two plans.
        let mut cache = Cache::bounded(8, per_plan * 2);
        let a = get(&mut cache, 1);
        assert!(Arc::ptr_eq(&a, &get(&mut cache, 1)) && cache.hits == 1);
        let b = get(&mut cache, 2);
        assert_eq!((cache.len(), cache.total_steps()), (2, per_plan * 2));
        // Touch rows 1 so rows 2 evicts on rows 4.
        assert!(Arc::ptr_eq(&a, &get(&mut cache, 1)));
        let c = get(&mut cache, 4);
        assert_eq!((cache.len(), cache.total_steps()), (2, per_plan * 2));
        assert!(!Arc::ptr_eq(&b, &c) && Arc::ptr_eq(&a, &get(&mut cache, 1)));
        assert!(!Arc::ptr_eq(&b, &get(&mut cache, 2)));
        // Partial trim keeps hottest plans within caps.
        let mut hot = Cache::default();
        let [p1, p2, p3, p4] = [1, 2, 3, 4].map(|n| get(&mut hot, n));
        assert!(Arc::ptr_eq(&p1, &get(&mut hot, 1)));
        assert_eq!(hot.trim_to(2, per_plan * 2), 2);
        assert_eq!((hot.len(), hot.total_steps()), (2, per_plan * 2));
        assert!(Arc::ptr_eq(&p1, &get(&mut hot, 1)) && Arc::ptr_eq(&p4, &get(&mut hot, 4)));
        assert!(!Arc::ptr_eq(&p2, &get(&mut hot, 2)) && !Arc::ptr_eq(&p3, &get(&mut hot, 3)));
    }

    #[test]
    fn cache_canonicalizes_unused_upto() {
        let g = scale_add_chain(2);
        let dev = scale_add_device();
        let mut cache = Cache::default();
        cache.set_unified(true);
        let upto = [Context, Segments];
        let s1 = [(Rows, 4), (Context, 256), (Segments, 1)];
        let s2 = [(Rows, 4), (Context, 2048), (Segments, 4)];
        let (p1, b1) = cache
            .wanting_shared(&g, 0, Wants::ALL, &s1, &upto, &dev)
            .unwrap();
        let (p2, b2) = cache
            .wanting_shared(&g, 0, Wants::ALL, &s2, &upto, &dev)
            .unwrap();
        assert!(Arc::ptr_eq(&p1, &p2));
        assert_eq!(b1, vec![(Context, 256), (Segments, 1)]);
        assert_eq!(b2, vec![(Context, 2048), (Segments, 4)]);
    }

    #[test]
    fn assign_skips_multirank_live() {
        let g = scale_add_chain(3);
        let dev = scale_add_device();
        let mut selected = select(&g, 0, &[(Rows, 4)], &dev).unwrap();
        for (i, op) in selected.ops.iter_mut().enumerate() {
            op.site = Some(format!("layer.{i}.op"));
        }
        let order = schedule(&selected);
        let single = assign(&selected, &order);
        assert!(!single.layer_live.is_empty());
        for (_, spans) in &single.layer_live {
            assert_eq!(spans.capacity(), spans.len());
        }
        selected.ranks = 6;
        let ranked = assign(&selected, &order);
        assert!(ranked.layer_live.is_empty());
        assert_eq!(scratch_bytes(&selected, &order), ranked.scratch());
    }
}
