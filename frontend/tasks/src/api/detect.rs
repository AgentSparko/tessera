//! Object detection (and pose / open-vocab) request and response types.

use crate::Error;
use serde::Serialize;

/// Parameters for one object detection request.
#[derive(Clone, Debug)]
pub struct DetectRequest {
    pub image: Vec<u8>,
    pub conf: f32,
    pub iou: f32,
    pub max_det: usize,
    pub imgsz: Option<usize>,
    pub classes: Option<Vec<String>>,
}

impl DetectRequest {
    /// Creates a request for `image` with standard YOLO defaults.
    pub fn new(image: Vec<u8>) -> Self {
        Self {
            image,
            conf: 0.25,
            iou: 0.45,
            max_det: 300,
            imgsz: None,
            classes: None,
        }
    }
}

/// Bounding box in original image pixels (`xyxy`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// One detected object with optional pose keypoints.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Detection {
    pub label: String,
    pub class_id: usize,
    pub confidence: f32,
    #[serde(rename = "box")]
    pub bbox: BoundingBox,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keypoints: Option<Vec<[f32; 3]>>,
}

/// Stage latency breakdown in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct DetectTiming {
    pub decode: f64,
    pub preprocess: f64,
    pub inference: f64,
    pub postprocess: f64,
    pub total: f64,
}

/// Full detection output for one image.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DetectResult {
    pub width: usize,
    pub height: usize,
    pub detections: Vec<Detection>,
    pub timing_ms: DetectTiming,
}

/// Static metadata advertised on `/v1/models`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectInfo {
    pub task: &'static str,
    pub image_size: usize,
    pub classes: Vec<String>,
}

/// Object detection model interface. Calls can block.
pub trait Detect: Send + Sync {
    fn info(&self) -> DetectInfo;
    fn detect(&self, req: &DetectRequest) -> Result<DetectResult, Error>;
}
