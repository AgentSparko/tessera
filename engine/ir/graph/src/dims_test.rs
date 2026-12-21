use crate::*;
use DimName::*;

fn dims() -> Vec<Dim> {
    vec![
        Dim::bounded(Rows, 64),
        Dim::bounded(Context, 64),
        Dim::fixed(Hidden, 8),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 4),
    ]
}

#[test]
fn normal_form() {
    let d = dims();
    let p = |e: DimExpr| e.poly(&d).unwrap();
    assert_eq!(p(Hidden * 3), p(DimExpr::from(3) * Hidden));
    assert_eq!(p(Hidden * 3).as_const(), Some(24));
    assert_eq!(p(Rows * Hidden), p(DimExpr::from(8) * Rows));
    assert_ne!(p(Rows.into()), p(Context.into()));
    assert_eq!(p(Rows * Context), p(Context * Rows));
    let at_max = |_: DimName| Some(64);
    assert_eq!(p(Rows * Hidden + 1).eval(&at_max), Some(513));
    // A slice may end inside a covering axis.
    assert!(p(Hidden + Rows).covers(&p(Hidden.into())));
    assert!(!p(Hidden.into()).covers(&p(Hidden + Rows)));
    assert!(!p(Rows.into()).covers(&p(Context.into())));
}

#[test]
fn fixed_by_value() {
    let d = dims();
    let heads = Shape::from([Rows, Heads, HeadDim]);
    assert_eq!(heads.elements(&d), Shape::from([Rows, Hidden]).elements(&d));
    assert_ne!(
        heads.elements(&d),
        Shape::from([Context, Hidden]).elements(&d)
    );
}

#[test]
fn undeclared_dim() {
    assert_eq!(DimExpr::from(Vocab).poly(&dims()), Err(Vocab));
}

#[test]
fn poly_overflow_explicit() {
    let d = dims();
    let sum = (DimExpr::Const(u64::MAX) + DimExpr::Const(1))
        .poly(&d)
        .unwrap();
    assert_eq!(sum.as_const(), None);
    assert_eq!(sum.eval(&|_| None), None);
    let product = (DimExpr::Const(u64::MAX) * DimExpr::Const(2))
        .poly(&d)
        .unwrap();
    assert_eq!(product.as_const(), None);
    let expr = DimExpr::Const(u64::MAX) + DimExpr::Const(1);
    assert_eq!(expr.value(&d, &|_| None), None);
}

#[test]
fn dim_names_spelled() {
    const WIDE: DimName = DimName::named("Wide");
    let text = serde_json::to_string(&[Rows, WIDE]).unwrap();
    assert_eq!(text, r#"["Rows","Wide"]"#);
    let back: Vec<DimName> = serde_json::from_str(&text).unwrap();
    assert_eq!(back, [Rows, WIDE]);
}
