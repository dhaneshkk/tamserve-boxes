//! A camera with `colour = true` hands over packed RGB with its luma as the gray plane; a gray
//! camera's frames are unchanged. From a red clip made here with jpegenc + avimux (plugins-good);
//! skipped without them.
#![cfg(feature = "cameras")]

use std::sync::Arc;
use std::time::{Duration, Instant};

use gstreamer::prelude::*;
use tamserve_boxes::camera::{self, luma, Bell, Opening, Source};
use tamserve_boxes::config::{Camera, DecodeSection, Decoder};

fn clip(path: &std::path::Path) -> bool {
    gstreamer::init().unwrap();
    if gstreamer::ElementFactory::find("jpegenc").is_none() || gstreamer::ElementFactory::find("avimux").is_none() {
        return false;
    }
    let p = gstreamer::parse::launch(&format!(
        "videotestsrc pattern=solid-color foreground-color=0xffd02010 num-buffers=50 ! \
         video/x-raw,width=160,height=96,framerate=25/1 ! jpegenc quality=100 ! avimux ! filesink location={}",
        path.display())).unwrap();
    p.set_state(gstreamer::State::Playing).unwrap();
    let ok = p.bus().unwrap().timed_pop_filtered(gstreamer::ClockTime::from_seconds(20),
        &[gstreamer::MessageType::Eos, gstreamer::MessageType::Error]).is_some_and(|m| m.type_() == gstreamer::MessageType::Eos);
    p.set_state(gstreamer::State::Null).unwrap();
    ok
}

fn first_frame(video: &std::path::Path, colour: bool) -> camera::Frame {
    let cam = Camera { name: if colour { "colour" } else { "gray" }.into(), url: video.display().to_string(), onvif: None,
                       user: None, password: None, look_every: None, weight: 1.0, record: false, live: false, encode: false,
                       colour, motion_mask: Vec::new(), safety: None, iogp: None };
    let src = Source::open(cam, &Opening::from(&DecodeSection { decoder: Decoder::Software, ..Default::default() }),
                           Arc::new(Bell::default())).unwrap();
    let t0 = Instant::now();
    loop {
        if let Some(f) = src.take() { return f; }
        assert!(t0.elapsed() < Duration::from_secs(20), "no frame");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn colour_cameras_hand_over_rgb_and_its_luma() {
    let dir = std::env::temp_dir().join(format!("tsb-colour-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let video = dir.join("red.avi");
    if !clip(&video) {
        return eprintln!("skipped: no jpegenc / avimux to make the clip");
    }
    camera::init(Decoder::Software).unwrap();
    let f = first_frame(&video, true);
    let rgb = f.rgb.as_ref().expect("a colour camera's frame has rgb");
    assert_eq!((f.width, f.height, rgb.len()), (160, 96, 160 * 96 * 3));
    let mid = (48 * 160 + 80) * 3;
    let (r, g, b) = (rgb[mid], rgb[mid + 1], rgb[mid + 2]);
    assert!(r > 180 && g < 70 && b < 50, "expected the clip's red-orange, got {r} {g} {b}");
    for (k, p) in rgb.chunks_exact(3).enumerate() {
        assert_eq!(f.pixels[k], luma(p[0], p[1], p[2]));
    }
    assert!(f.chroma.unwrap() > 20.0, "a saturated colour frame has a high chroma score");
    let g = first_frame(&video, false);
    assert!(g.rgb.is_none());
    assert_eq!((g.width, g.height), (160, 96));
    assert!((g.pixels[48 * 160 + 80] as i32 - f.pixels[48 * 160 + 80] as i32).abs() <= 8, "gray plane ~ the colour frame's luma");
    let _ = std::fs::remove_dir_all(&dir);
}
