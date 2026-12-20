use crate::Stored;
use tessera_engine::storage::named;

#[test]
fn names_round_trip() {
    let form = Stored::Form(named("u32").unwrap());
    let names = ["f32", "bf16", "f16", "other"];
    for (name, stored) in
        names
            .into_iter()
            .zip([Stored::F32, Stored::BF16, Stored::F16, Stored::Other])
    {
        assert_eq!(stored.name(), name);
        assert_eq!(Stored::parse(name).unwrap(), stored);
    }
    assert_eq!(Stored::parse(form.name()).unwrap().name(), "u32");
}

#[test]
fn unknown_name_fails() {
    let e = Stored::parse("q9_9").unwrap_err();
    assert!(e.to_string().contains("q9_9"), "{e}");
}

use crate::{Error, Offer, Slice};

struct Inner;

impl Offer for Inner {
    fn slices(&self) -> Vec<Slice> {
        Vec::new()
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        (name == "x").then_some(0.5)
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Err(Error::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Err(Error::Missing(name.into()))
    }
}

struct Wrap {
    inner: Inner,
}

impl Offer for Wrap {
    fn slices(&self) -> Vec<Slice> {
        self.inner.slices()
    }
    crate::forward_offer!(self.inner, n => n; input_scale);
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.inner.floats(name)
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        self.inner.packed(name)
    }
}

#[test]
fn forwards_input_scale() {
    let w = Wrap { inner: Inner };
    assert_eq!(w.input_scale("x"), Some(0.5));
    assert_eq!(w.input_scale("y"), None);
}
