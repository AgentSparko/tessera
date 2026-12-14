use crate::http::answer;
use crate::pipeline::clip_for;
use tessera_http::{Body, Request};
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateVideo, Image, Refused, Video, VideoRequest};

/// A frame a second asked, at the asked width.
struct Clip;
impl GenerateVideo for Clip {
    fn generate(&self, r: &VideoRequest) -> Result<Video, Error> {
        if r.prompt.is_empty() {
            return Err(Refused("the prompt has no tokens".into(), "prompt").into());
        }
        if r.prompt == "boom" {
            return Err("device fault".into());
        }
        let frame = Image {
            width: 1,
            height: 1,
            rgba: vec![0; 4],
        };
        let frames = vec![frame; r.seconds.unwrap_or(1.0) as usize];
        let rate = r.aspect.map_or(0, |a| a[0] as u32);
        Ok(Video {
            frames,
            fps: 24,
            audio: vec![vec![0.5; 3]; 2],
            rate,
        })
    }
}

fn post(clip: Option<&Clip>, body: &str) -> (u16, Vec<u8>) {
    let (method, path) = ("POST".to_string(), "/v1/videos".to_string());
    let req = Request {
        method,
        path,
        query: String::new(),
        headers: vec![],
        body: body.into(),
    };
    let response = answer("h3", clip.map(|c| c as &dyn GenerateVideo), &req);
    let Body::Full { bytes, .. } = response.body else {
        panic!("a full body")
    };
    (response.status, bytes)
}

/// Each entry's name and bytes, after checking its header sum.
fn entries(archive: &[u8]) -> Vec<(String, &[u8])> {
    let (mut at, mut out) = (0, Vec::new());
    while archive[at..at + 512].iter().any(|b| *b != 0) {
        let mut head = archive[at..at + 512].to_vec();
        let octal = |h: &[u8]| {
            let text = std::str::from_utf8(h).unwrap();
            usize::from_str_radix(text.trim_end_matches('\0'), 8).unwrap()
        };
        let sum = octal(&head[148..154]);
        head[148..156].fill(b' ');
        assert_eq!(sum, head.iter().map(|b| usize::from(*b)).sum::<usize>());
        let size = octal(&head[124..135]);
        let end = head.iter().position(|b| *b == 0).unwrap();
        let name = String::from_utf8_lossy(&head[..end]).into_owned();
        out.push((name, &archive[at + 512..at + 512 + size]));
        at += 512 + size.next_multiple_of(512);
    }
    out
}

#[test]
fn route_round_trips() {
    let body = r#"{"model": "h3", "prompt": "a fox", "seconds": 3, "size": "1280x720"}"#;
    let (status, bytes) = post(Some(&Clip), body);
    assert_eq!(status, 200);
    let got = entries(&bytes);
    let names: Vec<&str> = got.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(
        names,
        [
            "clip.json",
            "frame_00000.png",
            "frame_00001.png",
            "frame_00002.png",
            "audio.wav"
        ]
    );
    assert_eq!(got[0].1, br#"{"fps":24,"frames":3,"sample_rate":1280}"#);
    assert_eq!(got[4].1.len(), 44 + 12);
}

#[test]
fn route_refusals() {
    for (body, status) in [
        (r#"{"prompt": "x", "extra": 1}"#, 400),
        (r#"{"prompt": "x", "seconds": -1}"#, 400),
        (r#"{"prompt": "x", "seconds": 1e300}"#, 400),
        (r#"{"prompt": "x", "steps": 1}"#, 400),
        (r#"{"prompt": "x", "steps": 9999}"#, 400),
        (r#"{"prompt": "x", "size": "wide"}"#, 400),
        (r#"{"prompt": "x", "size": "0x0"}"#, 400),
        (r#"{"prompt": "x", "size": "NaNx720"}"#, 400),
        (r#"{"prompt": ""}"#, 400),
        (r#"{"prompt": "boom"}"#, 500),
        (r#"{"prompt": "x", "model": "other"}"#, 404),
    ] {
        let (got, bytes) = post(Some(&Clip), body);
        assert_eq!(got, status, "{body}");
        if status == 500 {
            let text = String::from_utf8(bytes).unwrap();
            assert!(text.contains("InternalServerError"), "{text}");
        }
    }
    assert_eq!(post(None, r#"{"prompt": "x"}"#).0, 400);
    let max = clip_for(15.0, [5.0, 15.0], [17, 5], [768, 1344], 16).unwrap();
    assert!(max.frames as f64 / 24.0 <= 15.0 && max.frames % 17 == 5);
    assert!(clip_for(2.0, [5.0, 15.0], [17, 5], [768, 1344], 16).is_err());
}
