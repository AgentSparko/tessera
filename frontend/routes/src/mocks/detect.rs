//! Boxes for `/v1/detect`.
use tessera_tasks::Error;
use tessera_tasks::api::{
    BoundingBox, Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection,
};
/// One `person` box over any image it can decode.
pub(super) struct MockDetect;

impl Detect for MockDetect {
    fn info(&self) -> DetectInfo {
        DetectInfo {
            task: "detect",
            image_size: 640,
            classes: vec!["person".into(), "bus".into()],
        }
    }

    fn detect(&self, req: &DetectRequest) -> Result<DetectResult, Error> {
        let img = tessera_engine::codec::decode_image(&req.image)?;
        Ok(DetectResult {
            width: img.width,
            height: img.height,
            detections: vec![Detection {
                label: "person".into(),
                class_id: 0,
                confidence: req.conf,
                bbox: BoundingBox {
                    x1: 1.0,
                    y1: 2.0,
                    x2: 3.0,
                    y2: 4.0,
                },
                keypoints: None,
            }],
            timing_ms: DetectTiming::default(),
        })
    }
}
