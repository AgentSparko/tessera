//! Pictures for `/v1/images/generations`.
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, Sizes};
/// Red is the seed, blue the index.
pub(super) struct MockImage;
impl GenerateImage for MockImage {
    fn sizes(&self) -> Sizes {
        Sizes {
            step: 2,
            largest: 8,
            default: 2,
            rectangular: true,
        }
    }
    fn generate(
        &self,
        _: &str,
        n: usize,
        seed: u32,
        [width, height]: [usize; 2],
    ) -> Result<Vec<Image>, Error> {
        let one = |i: usize| Image {
            width,
            height,
            rgba: [seed as u8, 0, i as u8, 255].repeat(width * height),
        };
        Ok((0..n).map(one).collect())
    }
}
