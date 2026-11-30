//! Cameras read in this process with GStreamer, each kept open by a supervisor that
//! reconnects with backoff, and counted for health.
//!
//! A camera's stream goes `uridecodebin ! videoconvert ! videoscale ! appsink`. The
//! appsink takes the gray plane as the decoder made it (GRAY8, or the Y plane of NV12 or
//! I420, so there is usually no conversion at all) and keeps only the newest frame. The
//! camera's user and password are set on the RTSP source element as properties, never
//! put into a URL, a command line or a log.
//!
//! `Decoder::Vaapi` ranks GStreamer's VA-API decoders first, so H.264 and H.265 are
//! decoded on the integrated GPU; `Decoder::Software` ranks them out. Either way the
//! frames come back to the CPU for detection.
//!
//! A camera that records or is watched live is read once and its stream shared:
//! `urisourcebin ! parsebin ! h264parse|h265parse ! tee`, and from the tee
//! - `queue ! decodebin3 ! videoconvert ! videoscale ! appsink`: the gray frames, as above;
//! - `queue ! splitmuxsink(mpegtsmux)`: `segment_seconds` MPEG-TS segments, cut on
//!   keyframes, never decoded or encoded (see [`crate::retention`]);
//! - `queue ! mpegtsmux ! appsink`: the live stream, on a [`Tap`] (see [`crate::restream`]).
//!
//! MPEG-TS, not MP4, so that a segment cut short by a power cut still plays. Recording
//! and live view need H.264 or H.265; other streams (MJPEG) are only decoded.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::*;

use crate::config::{Camera, DecodeSection, Decoder, EncodeSection, Encoder};
use crate::restream::Tap;
use crate::{Error, Result};

/// Where a camera stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    /// Opening the stream; no frame yet.
    Connecting = 0,
    /// Frames are arriving.
    Up = 1,
    /// The stream failed or stalled; waiting to try again.
    Down = 2,
    /// A file that has been read to its end.
    Ended = 3,
    /// Removed from this box.
    Stopped = 4,
}

impl State {
    fn from_u8(v: u8) -> State {
        match v {
            0 => State::Connecting,
            1 => State::Up,
            2 => State::Down,
            3 => State::Ended,
            _ => State::Stopped,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            State::Connecting => "connecting",
            State::Up => "up",
            State::Down => "down",
            State::Ended => "ended",
            State::Stopped => "stopped",
        }
    }
}

pub(crate) use crate::now_ms;

/// A camera's health, updated by its supervisor and its frames, read by the metrics.
#[derive(Default)]
pub struct Health {
    state: AtomicU8,
    /// Frames the decoder handed over.
    pub decoded: AtomicU64,
    /// Frames a step used. The rest were replaced by a newer frame before a step came.
    pub used: AtomicU64,
    /// Times the stream was opened again after failing or stalling.
    pub reconnects: AtomicU64,
    /// When the newest frame arrived, in ms since 1970; 0 before the first.
    pub last_frame_ms: AtomicU64,
    /// When the current connection's first frame arrived; 0 while not up.
    pub up_since_ms: AtomicU64,
    /// Counts connections: a new one means the tracker starts this camera afresh.
    pub generation: AtomicU64,
    pub width: AtomicU64,
    pub height: AtomicU64,
    /// Recorded segments started.
    pub segments: AtomicU64,
    /// Steps on which motion was seen (when `[motion]` is on).
    pub motion_steps: AtomicU64,
    /// Looks not made because the camera was quiet with nothing followed.
    pub looks_skipped: AtomicU64,
    /// Times the whole picture changed at once (the light) and motion started over.
    pub lighting_resets: AtomicU64,
    /// 1 while motion is held open.
    pub moving: AtomicBool,
    /// [`crate::light::Mode::code`]: 0 unknown, 1 day, 2 night (IR).
    pub light_mode: AtomicU8,
    /// Times the light switched (IR cut filter, floodlights) and a settle started.
    pub light_switches: AtomicU64,
    /// 1 while the camera is settling after a switch and is not looked at.
    pub settling: AtomicBool,
    /// Frames and bytes the encoder has produced (cameras with `encode = true`).
    pub encoded: AtomicU64,
    pub encoded_bytes: AtomicU64,
    /// Times the encoder's backlog was full, so a frame was dropped rather than stall decoding.
    pub encode_dropped: AtomicU64,
    last_error: Mutex<String>,
}

impl Health {
    pub fn state(&self) -> State {
        State::from_u8(self.state.load(Ordering::Relaxed))
    }
    fn set(&self, s: State) {
        self.state.store(s as u8, Ordering::Relaxed);
    }
    pub fn last_error(&self) -> String {
        self.last_error.lock().unwrap().clone()
    }
    pub(crate) fn fail(&self, why: String) {
        *self.last_error.lock().unwrap() = why;
    }
    /// Seconds since the newest frame, if there has been one.
    pub fn frame_age(&self) -> Option<f64> {
        match self.last_frame_ms.load(Ordering::Relaxed) {
            0 => None,
            t => Some(now_ms().saturating_sub(t) as f64 / 1000.0),
        }
    }
}

/// A decoded frame, packed: width bytes per row.
pub struct Frame {
    pub pixels: Vec<u8>,
    pub width: usize,
    pub height: usize,
    /// The frame's number on this connection, from 1.
    pub number: u64,
    pub generation: u64,
    /// How far its colour is from neutral ([`crate::light::chroma`]), when the decoder
    /// gave colour planes; `None` for a gray stream.
    pub chroma: Option<f32>,
    /// The frame in colour, packed RGB (3 x width bytes per row), for a camera with
    /// `colour = true`; `pixels` is then its BT.601 luma, `(77 R + 150 G + 29 B + 128) >> 8`.
    pub rgb: Option<Vec<u8>>,
}

/// Wakes the step loop when any camera has a new frame.
#[derive(Default)]
pub struct Bell {
    count: Mutex<u64>,
    cv: Condvar,
}

impl Bell {
    fn ring(&self) {
        *self.count.lock().unwrap() += 1;
        self.cv.notify_all();
    }
    /// Wait until a ring after `seen`, or `timeout`. Returns the latest count.
    pub fn wait(&self, seen: u64, timeout: Duration) -> u64 {
        let g = self.count.lock().unwrap();
        let (g, _) = self.cv.wait_timeout_while(g, timeout, |c| *c == seen).unwrap();
        *g
    }
    pub fn count(&self) -> u64 {
        *self.count.lock().unwrap()
    }
}

/// Reconnect delays: `first`, doubling up to `max`, each scaled by a random 0.5 to 1 so
/// that cameras that failed together do not all knock at once.
#[derive(Clone, Copy, Debug)]
pub struct Backoff {
    pub first: f64,
    pub max: f64,
}

impl Backoff {
    pub fn delay(&self, failures: u32) -> Duration {
        let base = (self.first * 2f64.powi(failures.min(30) as i32)).min(self.max);
        let mut b = [0u8; 2];
        let _ = getrandom::fill(&mut b);
        let jitter = 0.5 + 0.5 * (u16::from_le_bytes(b) as f64 / u16::MAX as f64);
        Duration::from_secs_f64(base * jitter)
    }
}

/// How sources are opened, from the config's `[decode]`.
#[derive(Clone, Debug)]
pub struct Opening {
    pub decoder: Decoder,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub tcp: bool,
    pub stall: Duration,
    pub backoff: Backoff,
    pub realtime: bool,
    /// Where cameras with `record = true` write their segments, and how long each is.
    pub record: Option<RecordTo>,
    /// How cameras with `encode = true` are encoded, from the frames decoded for detection.
    pub encode: Option<EncodeSection>,
}

impl Opening {
    pub fn with_encode(mut self, e: Option<EncodeSection>) -> Self {
        self.encode = e;
        self
    }
}

#[derive(Clone, Debug)]
pub struct RecordTo {
    pub dir: PathBuf,
    pub segment: Duration,
}

impl From<&DecodeSection> for Opening {
    fn from(d: &DecodeSection) -> Self {
        Opening {
            decoder: d.decoder,
            width: d.width,
            height: d.height,
            tcp: d.tcp.unwrap_or(true),
            stall: Duration::from_secs_f64(d.stall_seconds.unwrap_or(10.0)),
            backoff: Backoff { first: d.backoff_first.unwrap_or(1.0), max: d.backoff_max.unwrap_or(30.0) },
            realtime: d.realtime,
            record: None,
            encode: None,
        }
    }
}

static INIT: std::sync::Once = std::sync::Once::new();

/// Start GStreamer and rank its decoders for `decoder`. Call once, before any source.
pub fn init(decoder: Decoder) -> Result<()> {
    let mut failed = None;
    INIT.call_once(|| {
        if let Err(e) = gst::init() {
            failed = Some(e.to_string());
        }
    });
    if let Some(e) = failed {
        return Err(Error::Invalid(format!("GStreamer could not start: {e}")));
    }
    let registry = gst::Registry::get();
    let va: Vec<gst::PluginFeature> = registry.features(gst::ElementFactory::static_type()).into_iter()
        .filter(|f| { let n = f.name(); n.starts_with("va") && n.ends_with("dec") })
        .collect();
    match decoder {
        Decoder::Auto => {}
        Decoder::Software => va.iter().for_each(|f| f.set_rank(gst::Rank::NONE)),
        Decoder::Vaapi => {
            if va.is_empty() {
                return Err(Error::Invalid("decoder = \"vaapi\", but GStreamer has no VA-API decoders here: install \
                    gstreamer1.0-plugins-bad and the GPU's VA driver (intel-media-va-driver), and check /dev/dri".into()));
            }
            va.iter().for_each(|f| f.set_rank(gst::Rank::PRIMARY + 100));
        }
    }
    Ok(())
}

/// A URI GStreamer can open: a path becomes file://.
fn uri(url: &str) -> Result<String> {
    if url.contains("://") {
        return Ok(url.to_string());
    }
    let p = std::fs::canonicalize(url).map_err(|e| Error::Invalid(format!("{url}: {e}")))?;
    Ok(format!("file://{}", p.display()))
}

fn is_live(uri: &str) -> bool {
    !uri.starts_with("file://")
}

/// One camera: its newest frame, its health, and the thread that keeps it open.
pub struct Source {
    pub camera: Camera,
    pub health: Arc<Health>,
    /// The live stream, for a camera with `live = true`.
    pub live: Option<Arc<Tap>>,
    newest: Arc<Mutex<Option<Frame>>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Source {
    /// Start reading `camera`; frames ring `bell`.
    pub fn open(camera: Camera, how: &Opening, bell: Arc<Bell>) -> Result<Source> {
        // An ONVIF camera's stream is looked up each time it is opened.
        let target = if camera.onvif.is_some() { None } else { Some(uri(&camera.url)?) };
        let health = Arc::new(Health::default());
        let newest = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        if camera.record && how.record.is_none() {
            return Err(Error::Invalid(format!("camera {:?} has record = true, but the config has no [record] dir", camera.name)));
        }
        let live = camera.live.then(|| Arc::new(Tap::new(512, 8)));
        let (h, n, s, cam, how, l) = (health.clone(), newest.clone(), stop.clone(), camera.clone(), how.clone(), live.clone());
        let thread = std::thread::Builder::new()
            .name(format!("camera {}", camera.name))
            .spawn(move || supervise(&cam, target.as_deref(), &how, &h, &n, &s, &bell, l.as_ref()))
            .map_err(Error::Io)?;
        Ok(Source { camera, health, live, newest, stop, thread: Some(thread) })
    }

    /// Tell its thread to stop, without waiting for it (dropping the source waits).
    pub fn stop_soon(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// The newest frame not yet taken, if any.
    pub fn take(&self) -> Option<Frame> {
        self.newest.lock().unwrap().take()
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.health.set(State::Stopped);
    }
}

/// What to open for `camera`: `target`, or for an ONVIF camera the stream it reports now.
#[cfg_attr(not(feature = "onvif"), allow(unused_variables))]
fn current_target(camera: &Camera, target: Option<&str>) -> std::result::Result<String, String> {
    if let Some(t) = target {
        return Ok(t.to_string());
    }
    #[cfg(feature = "onvif")]
    if let Some(o) = &camera.onvif {
        let options = crate::onvif::Options::from(o);
        return crate::onvif::resolve(&o.device, &crate::onvif::Want::parse(&o.stream),
                                     camera.user.as_deref(), camera.password.as_deref(), &options)
            .map_err(|e| format!("ONVIF: {e}"));
    }
    Err("no stream to open".into())
}

/// Keep `camera` open until told to stop: open, read, and on failure or a stall wait
/// the backoff and open again. A file is read once. An ONVIF camera's stream is looked up
/// on the camera before each attempt.
#[allow(clippy::too_many_arguments)]
fn supervise(camera: &Camera, target: Option<&str>, how: &Opening, health: &Arc<Health>, newest: &Arc<Mutex<Option<Frame>>>,
             stop: &AtomicBool, bell: &Arc<Bell>, live: Option<&Arc<Tap>>) {
    let mut failures = 0u32;
    while !stop.load(Ordering::Relaxed) {
        health.set(State::Connecting);
        health.generation.fetch_add(1, Ordering::Relaxed);
        let opened = Instant::now();
        let outcome = match current_target(camera, target) {
            Ok(t) => stream(camera, &t, how, health, newest, stop, bell, live),
            Err(why) => Outcome::Failed(why),
        };
        health.up_since_ms.store(0, Ordering::Relaxed);
        match outcome {
            Outcome::Stopped => break,
            Outcome::Ended => {
                health.set(State::Ended);
                bell.ring();
                break;
            }
            Outcome::Failed(why) => {
                health.fail(why);
                health.set(State::Down);
                // A connection that held for a while starts the backoff over.
                if opened.elapsed() > Duration::from_secs(30) {
                    failures = 0;
                }
                let wait = how.backoff.delay(failures);
                failures = failures.saturating_add(1);
                let until = Instant::now() + wait;
                while Instant::now() < until && !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(50).min(until - Instant::now()));
                }
                health.reconnects.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

enum Outcome {
    Stopped,
    Ended,
    Failed(String),
}

/// A name safe in a file path: letters, digits, '-', '_' and '.'; anything else becomes '_'.
fn safe(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect()
}

/// The segment number to start at, so a reconnect continues a camera's numbering and never
/// overwrites the segments it already wrote. `pattern` has one `%0Nd`.
fn next_index(pattern: &str) -> Result<u32> {
    let p = std::path::Path::new(pattern);
    let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    std::fs::create_dir_all(dir)?;
    let file = p.file_name().and_then(|f| f.to_str()).unwrap_or("");
    let Some(at) = file.find('%') else { return Ok(0) };
    let Some(end) = file[at..].find('d').map(|i| at + i) else { return Ok(0) };
    let (head, tail) = (&file[..at], &file[end + 1..]);
    let mut next = 0;
    for e in std::fs::read_dir(dir)?.flatten() {
        let n = e.file_name();
        let n = n.to_string_lossy();
        if let Some(num) = n.strip_prefix(head).and_then(|r| r.strip_suffix(tail)) {
            if let Ok(i) = num.parse::<u32>() {
                next = next.max(i + 1);
            }
        }
    }
    Ok(next)
}

/// The encoder branch of a camera's pipeline, after the decoded tee: a frame-rate cap, scaling,
/// and the encoder at its thread budget and low-delay settings, up to its parser (`encp`).
/// What it writes to is made by [`encode_sink`] and linked in code: a `splitmuxsink` inside a
/// bin parsed from a description cannot link its muxer, as the recorder found too.
fn encode_branch(e: &EncodeSection, tee: &str) -> String {
    let fps = e.fps.unwrap_or(25);
    let key = ((e.keyframe_seconds * fps as f64).round() as u32).max(1);
    let mut b = format!("{tee}. ! queue name=encq leaky=downstream max-size-buffers={} max-size-bytes=0 max-size-time=0 ! ", e.backlog);
    if let Some(f) = e.fps {
        b += &format!("videorate drop-only=true ! video/x-raw,framerate={f}/1 ! ");
    }
    let format = if e.encoder == Encoder::Vah265 { "NV12" } else { "I420" };
    b += "videoconvert ! ";
    let mut caps = format!("video/x-raw,format={format}");
    if let (Some(w), Some(h)) = (e.width, e.height) {
        b += "videoscale ! ";
        caps += &format!(",width={w},height={h}");
    }
    b += &caps;
    b += " ! ";
    b += &match e.encoder {
        // Low delay (pred-struct=1): no frame waits for later ones, and SVT-AV1's CBR needs it.
        // No lookahead: what keeps each encoder's memory small. Threads capped per encoder.
        Encoder::Svtav1 => {
            let rate = match e.bitrate_kbps { Some(k) => format!("target-bitrate={k} crf=-1"), None => format!("crf={}", e.crf) };
            format!("svtav1enc name=enc preset={} logical-processors={} intra-period-length={} {rate} \
                     parameters-string=\"pred-struct=1:lookahead=0\" ! av1parse name=encp", e.preset, e.threads, key - 1)
        }
        Encoder::Vah265 => {
            let rate = match e.bitrate_kbps { Some(k) => format!("rate-control=cbr bitrate={k}"), None => format!("rate-control=cqp qpi={}", e.crf.clamp(0, 51)) };
            format!("vah265enc name=enc key-int-max={key} b-frames=0 target-usage=7 {rate} ! h265parse name=encp")
        }
        Encoder::X265 => {
            let (rate, crf) = match e.bitrate_kbps { Some(k) => (format!("bitrate={k}"), String::new()), None => (String::new(), format!(":crf={}", e.crf)) };
            format!("x265enc name=enc speed-preset=ultrafast tune=zerolatency key-int-max={key} {rate} \
                     option-string=\"pools={}:frame-threads=1{crf}\" ! h265parse name=encp", e.threads)
        }
    };
    b
}

/// Where an encoded camera's video goes: Matroska segments numbered on from what is already
/// there (so a reconnect never overwrites), or nowhere (`output = "null"`).
fn encode_sink(camera: &Camera, e: &EncodeSection) -> Result<gst::Element> {
    if e.output == "null" {
        return gst::ElementFactory::make("fakesink").property("sync", false).build()
            .map_err(|_| Error::Invalid("GStreamer has no fakesink".into()));
    }
    let location = e.output.replace("{camera}", &safe(&camera.name));
    let start = next_index(&location)?;
    gst::ElementFactory::make("splitmuxsink")
        .property("location", &location)
        .property("start-index", i32::try_from(start).unwrap_or(i32::MAX))
        .property("max-size-time", (e.segment_seconds * 1e9) as u64)
        .property("max-files", e.max_files)
        .property("muxer-factory", "matroskamux")
        .property("async-finalize", true)
        .property("send-keyframe-requests", true)
        .build().map_err(|_| Error::Invalid("GStreamer has no splitmuxsink (gstreamer1.0-plugins-good)".into()))
}


fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The RTSP settings and the credentials, set on the source element as properties.
fn on_source_setup(src: &gst::Element, camera: &Camera, how: &Opening) {
    let (user, pw, tcp) = (camera.user.clone(), camera.password.clone(), how.tcp);
    src.connect("source-setup", false, move |args| {
        if let Ok(el) = args[1].get::<gst::Element>() {
            if el.find_property("user-id").is_some() {
                if let Some(u) = &user {
                    el.set_property("user-id", u);
                }
                if let Some(p) = &pw {
                    el.set_property("user-pw", p);
                }
            }
            if el.find_property("protocols").is_some() && tcp {
                el.set_property_from_str("protocols", "tcp");
            }
            if el.find_property("latency").is_some() {
                el.set_property("latency", 200u32);
            }
            if el.find_property("timeout").is_some() && el.find_property("tcp-timeout").is_some() {
                el.set_property("tcp-timeout", 10_000_000u64); // µs: a connection attempt gives up after 10 s
            }
        }
        None
    });
}

/// What follows a decoder: `videoconvert ! videoscale ! caps ! appsink`, the gray frames for
/// detection. With `encode`, the decoded frames are teed first: decode once, use twice. Each
/// branch has a leaky queue of its own, so neither the encoder nor detection can stall the
/// decoder or the other.
fn after_decoder(caps: &str, sync: bool, encode: Option<&str>) -> String {
    let detect = format!("videoconvert ! videoscale ! {caps} ! appsink name=sink max-buffers=1 drop=true sync={sync} \
                          enable-last-sample=false");
    match encode {
        None => detect,
        Some(enc) => format!("tee name=dt dt. ! queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 ! \
                              {detect} {enc}"),
    }
}

/// The decoding end: `queue ! decodebin3`, whose video is linked when it appears to a bin
/// [`after_decoder`]. Returns the queue, to feed, and the sink.
fn decoder(pipeline: &gst::Pipeline, caps: &str, sync: bool, encode: Option<(&str, &gst::Element)>)
           -> std::result::Result<(gst::Element, gst_app::AppSink), String> {
    let tail = gst::parse::bin_from_description(&after_decoder(caps, sync, encode.map(|e| e.0)), true)
        .map_err(|e| format!("could not build the decoder: {e}"))?;
    let sink = tail.by_name("sink").and_then(|s| s.downcast::<gst_app::AppSink>().ok()).ok_or("no appsink")?;
    let q = gst::ElementFactory::make("queue").property("max-size-time", 2_000_000_000u64)
        .property("max-size-buffers", 0u32).property("max-size-bytes", 0u32).build().map_err(|e| e.to_string())?;
    let dec = element("decodebin3")?;
    pipeline.add_many([&q, &dec, tail.upcast_ref()]).map_err(|e| e.to_string())?;
    q.link(&dec).map_err(|e| e.to_string())?;
    if let Some((_, out)) = encode {
        // The encoder's parser is the bin's ghosted src pad.
        pipeline.add(out).map_err(|e| e.to_string())?;
        tail.link(out).map_err(|e| format!("could not link the encoder to its output: {e}"))?;
    }
    let into = tail.static_pad("sink").ok_or("the decoder has no sink pad")?;
    dec.connect_pad_added(move |_, pad| {
        if !into.is_linked() && pad.current_caps().or_else(|| Some(pad.query_caps(None)))
            .is_some_and(|c| c.structure(0).is_some_and(|s| s.name().starts_with("video/"))) {
            let _ = pad.link(&into);
        }
    });
    Ok((q, sink))
}

fn element(factory: &str) -> std::result::Result<gst::Element, String> {
    gst::ElementFactory::make(factory).build().map_err(|_| format!("GStreamer has no {factory}: install its plugins"))
}

/// The shared pipeline: one source, parsed once, teed to the decoder, the recorder and
/// the live stream. Its parsebin's first video stream is linked when it appears.
#[allow(clippy::too_many_arguments)]
fn shared_pipeline(camera: &Camera, target: &str, how: &Opening, caps: &str, sync: bool, health: &Arc<Health>,
                   live: Option<&Arc<Tap>>, encode: Option<(&str, &gst::Element)>)
                   -> std::result::Result<(gst::Pipeline, gst_app::AppSink), String> {
    let pipeline = gst::Pipeline::new();
    let src = gst::ElementFactory::make("urisourcebin").property("uri", target).build()
        .map_err(|_| "GStreamer has no urisourcebin".to_string())?;
    on_source_setup(&src, camera, how);
    let parse = element("parsebin")?;
    pipeline.add_many([&src, &parse]).map_err(|e| e.to_string())?;
    // Added now, in the NULL state, and started with the pipeline: fed once the stream is known.
    let (decoded, sink) = decoder(&pipeline, caps, sync, encode)?;

    // The source's first stream that is not audio goes to parsebin; any others are dropped.
    let parse_in = parse.static_pad("sink").ok_or("parsebin has no sink pad")?;
    let p = pipeline.downgrade();
    src.connect_pad_added(move |_, pad| {
        let Some(pipeline) = p.upgrade() else { return };
        let audio = pad.current_caps().or_else(|| Some(pad.query_caps(None)))
            .and_then(|c| c.structure(0).map(|s| s.get::<&str>("media").is_ok_and(|m| m == "audio")))
            .unwrap_or(false);
        if !audio && !parse_in.is_linked() && pad.link(&parse_in).is_ok() {
            return;
        }
        if let Ok(f) = element("fakesink") {
            let _ = pipeline.add(&f);
            let _ = f.sync_state_with_parent();
            let _ = pad.link(&f.static_pad("sink").unwrap());
        }
    });

    let record = if camera.record { how.record.clone() } else { None };
    let (p, name, h, live, linked) = (pipeline.downgrade(), camera.name.clone(), health.clone(), live.cloned(), Arc::new(AtomicBool::new(false)));
    parse.connect_pad_added(move |_, pad| {
        let Some(pipeline) = p.upgrade() else { return };
        let caps = pad.current_caps().unwrap_or_else(|| pad.query_caps(None));
        let kind = caps.structure(0).map(|s| s.name().to_string()).unwrap_or_default();
        let drop_it = |pad: &gst::Pad| {
            if let Ok(f) = element("fakesink") {
                let _ = pipeline.add(&f);
                let _ = f.sync_state_with_parent();
                let _ = pad.link(&f.static_pad("sink").unwrap());
            }
        };
        if !kind.starts_with("video/") || linked.swap(true, Ordering::SeqCst) {
            return drop_it(pad);
        }
        let result = (|| -> std::result::Result<(), String> {
            let codec = match kind.as_str() {
                "video/x-h264" => Some(("h264parse", "video/x-h264")),
                "video/x-h265" => Some(("h265parse", "video/x-h265")),
                _ => None,
            };
            let Some((parser, media)) = codec else {
                // Not H.264 or H.265: decoded for detection only.
                if record.is_some() || live.is_some() {
                    h.fail(format!("{kind} can be followed but not recorded or watched live: that needs H.264 or H.265"));
                }
                return pad.link(&decoded.static_pad("sink").unwrap()).map(|_| ()).map_err(|e| e.to_string());
            };
            let parser = element(parser)?;
            // The stream's parameter sets before every keyframe: each segment, and a viewer
            // who joins mid-stream, can be decoded from its first keyframe on its own.
            parser.set_property("config-interval", -1i32);
            let byte_stream = gst::Caps::builder(media).field("stream-format", "byte-stream").field("alignment", "au").build();
            let filter = gst::ElementFactory::make("capsfilter").property("caps", &byte_stream).build().map_err(|e| e.to_string())?;
            let tee = element("tee")?;
            pipeline.add_many([&parser, &filter, &tee]).map_err(|e| e.to_string())?;
            gst::Element::link_many([&parser, &filter, &tee]).map_err(|e| e.to_string())?;
            let branch = |to: &gst::Element, leaky: bool| -> std::result::Result<(), String> {
                let q = gst::ElementFactory::make("queue").property("max-size-time", 2_000_000_000u64)
                    .property("max-size-buffers", 0u32).property("max-size-bytes", 0u32).build().map_err(|e| e.to_string())?;
                if leaky {
                    q.set_property_from_str("leaky", "downstream");
                }
                pipeline.add(&q).map_err(|e| e.to_string())?;
                q.link(to).map_err(|e| e.to_string())?;
                tee.link(&q).map_err(|e| e.to_string())?;
                q.sync_state_with_parent().map_err(|e| e.to_string())
            };
            // The decoder's queue is already there; the tee feeds it directly.
            tee.link(&decoded).map_err(|e| e.to_string())?;
            if let Some(rec) = &record {
                let dir = rec.dir.join(&name);
                crate::retention::private_dir(&dir).map_err(|e| format!("cannot record to {}: {e}", dir.display()))?;
                let split = gst::ElementFactory::make("splitmuxsink")
                    .property("max-size-time", rec.segment.as_nanos() as u64)
                    .property("muxer-factory", "mpegtsmux")
                    .property("async-finalize", false)
                    // Whole 7-packet writes through a 16 KB buffer: a crash loses at most that
                    // much of the open segment (what the kernel has not written yet aside).
                    .property("muxer-properties", gst::Structure::builder("properties").field("alignment", 7i32).build())
                    .property("sink-properties", gst::Structure::builder("properties").field("buffer-size", 16_384u32).build())
                    .build().map_err(|_| "GStreamer has no splitmuxsink (gstreamer1.0-plugins-good)".to_string())?;
                let h2 = h.clone();
                // Each segment is named by when it starts, in ms since 1970.
                split.connect("format-location", false, move |_| {
                    h2.segments.fetch_add(1, Ordering::Relaxed);
                    Some(dir.join(format!("{}.ts", now_ms())).to_string_lossy().to_string().to_value())
                });
                pipeline.add(&split).map_err(|e| e.to_string())?;
                split.sync_state_with_parent().map_err(|e| e.to_string())?;
                branch(&split, false)?;
            }
            if let Some(tap) = &live {
                let mux = gst::ElementFactory::make("mpegtsmux").property("alignment", 7i32).build()
                    .map_err(|_| "GStreamer has no mpegtsmux (gstreamer1.0-plugins-bad)".to_string())?;
                let out = gst_app::AppSink::builder().sync(false).max_buffers(64).drop(false).build();
                let tap = tap.clone();
                out.set_callbacks(gst_app::AppSinkCallbacks::builder().new_sample(move |s| {
                    let sample = s.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                    if let Some(map) = sample.buffer().and_then(|b| b.map_readable().ok()) {
                        tap.publish(map.as_slice());
                    }
                    Ok(gst::FlowSuccess::Ok)
                }).build());
                pipeline.add_many([&mux, out.upcast_ref()]).map_err(|e| e.to_string())?;
                mux.link(&out).map_err(|e| e.to_string())?;
                mux.sync_state_with_parent().map_err(|e| e.to_string())?;
                out.sync_state_with_parent().map_err(|e| e.to_string())?;
                branch(&mux, true)?;
            }
            for e in [&parser, &filter, &tee] {
                e.sync_state_with_parent().map_err(|e| e.to_string())?;
            }
            pad.link(&parser.static_pad("sink").unwrap()).map(|_| ()).map_err(|e| e.to_string())
        })();
        if let Err(e) = result {
            // Posted as an error: the bus loop fails the connection and it is tried again.
            let _ = pipeline.post_message(gst::message::Error::builder(gst::CoreError::Negotiation, &e).build());
        }
    });
    Ok((pipeline, sink))
}

/// The pipeline of a camera that is neither recorded nor watched live: `uridecodebin !` and
/// [`after_decoder`] (detection, and the encoder if the camera is encoded).
fn simple_pipeline(camera: &Camera, target: &str, how: &Opening, caps: &str, sync: bool,
                   encode: Option<(&str, &gst::Element)>) -> std::result::Result<(gst::Pipeline, gst_app::AppSink), String> {
    let desc = format!("uridecodebin name=src uri={} ! {}", quote(target), after_decoder(caps, sync, encode.map(|e| e.0)));
    let pipeline = gst::parse::launch(&desc).map_err(|e| format!("could not build the pipeline: {e}"))?
        .downcast::<gst::Pipeline>().map_err(|_| "not a pipeline".to_string())?;
    if let Some((_, out)) = encode {
        let parser = pipeline.by_name("encp").ok_or("the encoder has no parser")?;
        pipeline.add(out).map_err(|e| e.to_string())?;
        parser.link(out).map_err(|e| format!("could not link the encoder to its output: {e}"))?;
    }
    if let Some(src) = pipeline.by_name("src") {
        on_source_setup(&src, camera, how);
    }
    let sink = pipeline.by_name("sink").and_then(|s| s.downcast::<gst_app::AppSink>().ok()).ok_or("no appsink")?;
    Ok((pipeline, sink))
}

/// One connection, until it ends, fails, stalls or is stopped.
#[allow(clippy::too_many_arguments)]
fn stream(camera: &Camera, target: &str, how: &Opening, health: &Arc<Health>, newest: &Arc<Mutex<Option<Frame>>>,
          stop: &AtomicBool, bell: &Arc<Bell>, live: Option<&Arc<Tap>>) -> Outcome {
    // A colour camera's frames are converted to packed RGB (videoconvert follows the stream's
    // colorimetry); the others keep the gray plane the decoder made.
    let mut caps = if camera.colour { "video/x-raw,format=RGB".to_string() }
                   else { "video/x-raw,format=(string){GRAY8,NV12,I420,YV12,NV21}".to_string() };
    if let (Some(w), Some(h)) = (how.width, how.height) {
        caps += &format!(",width={w},height={h}");
    }
    let sync = how.realtime || !is_live(target);
    let shared = (camera.record && how.record.is_some()) || live.is_some();
    let encode = match (&how.encode, camera.encode) {
        (Some(e), true) => match encode_sink(camera, e) {
            Ok(out) => Some((encode_branch(e, "dt"), out)),
            Err(err) => return Outcome::Failed(format!("cannot set up the encoder: {err}")),
        },
        _ => None,
    };
    let enc = encode.as_ref().map(|(chain, out)| (chain.as_str(), out));
    let built = if shared {
        shared_pipeline(camera, target, how, &caps, sync, health, live, enc)
    } else {
        simple_pipeline(camera, target, how, &caps, sync, enc)
    };
    let (pipeline, sink) = match built {
        Ok(b) => b,
        Err(e) => return Outcome::Failed(e),
    };
    if encode.is_some() {
        // Count what the encoder produces, and how often its backlog was full. by_name looks
        // into the decoder's bin too, where a recorded or live camera's encoder sits.
        if let Some(pad) = pipeline.by_name("enc").and_then(|e| e.static_pad("src")) {
            let h = health.clone();
            pad.add_probe(gst::PadProbeType::BUFFER, move |_, info| {
                if let Some(b) = info.buffer() {
                    h.encoded.fetch_add(1, Ordering::Relaxed);
                    h.encoded_bytes.fetch_add(b.size() as u64, Ordering::Relaxed);
                }
                gst::PadProbeReturn::Ok
            });
        }
        if let Some(q) = pipeline.by_name("encq") {
            let h = health.clone();
            q.connect("overrun", false, move |_| {
                h.encode_dropped.fetch_add(1, Ordering::Relaxed);
                None
            });
        }
    }
    let generation = health.generation.load(Ordering::Relaxed);
    let (h, n, b) = (health.clone(), newest.clone(), bell.clone());
    let mut count = 0u64;
    sink.set_callbacks(gst_app::AppSinkCallbacks::builder().new_sample(move |s| {
        let sample = s.pull_sample().map_err(|_| gst::FlowError::Eos)?;
        let (Some(caps), Some(buffer)) = (sample.caps(), sample.buffer()) else { return Ok(gst::FlowSuccess::Ok) };
        let Ok(info) = gst_video::VideoInfo::from_caps(caps) else { return Err(gst::FlowError::NotNegotiated) };
        let Ok(frame) = gst_video::VideoFrameRef::from_buffer_ref_readable(buffer, &info) else { return Err(gst::FlowError::Error) };
        let (w, ht) = (info.width() as usize, info.height() as usize);
        let stride = frame.plane_stride()[0] as usize;
        let Ok(y) = frame.plane_data(0) else { return Err(gst::FlowError::Error) };
        // The gray plane, packed. Reuse the buffers the step loop has not taken yet, if any.
        let mut slot = n.lock().unwrap();
        let (mut pixels, mut rgb) = slot.take().map(|f| (f.pixels, f.rgb)).unwrap_or_default();
        pixels.resize(w * ht, 0);
        let chroma = if info.format() == gst_video::VideoFormat::Rgb {
            let rgb = rgb.get_or_insert_with(Vec::new);
            rgb.resize(w * ht * 3, 0);
            for r in 0..ht {
                let row = &y[r * stride..r * stride + 3 * w];
                rgb[r * w * 3..(r + 1) * w * 3].copy_from_slice(row);
                for (g, p) in pixels[r * w..(r + 1) * w].iter_mut().zip(row.chunks_exact(3)) {
                    *g = luma(p[0], p[1], p[2]);
                }
            }
            Some(chroma_of_rgb(rgb, w, ht))
        } else {
            rgb = None;
            for r in 0..ht {
                pixels[r * w..(r + 1) * w].copy_from_slice(&y[r * stride..r * stride + w]);
            }
            chroma_of(&frame, &info)
        };
        count += 1;
        *slot = Some(Frame { pixels, width: w, height: ht, number: count, generation, chroma, rgb });
        drop(slot);
        let t = now_ms();
        h.decoded.fetch_add(1, Ordering::Relaxed);
        h.last_frame_ms.store(t, Ordering::Relaxed);
        h.width.store(w as u64, Ordering::Relaxed);
        h.height.store(ht as u64, Ordering::Relaxed);
        if h.state() != State::Up {
            h.up_since_ms.store(t, Ordering::Relaxed);
            h.set(State::Up);
        }
        b.ring();
        Ok(gst::FlowSuccess::Ok)
    }).build());

    if let Err(e) = pipeline.set_state(gst::State::Playing) {
        let _ = pipeline.set_state(gst::State::Null);
        return Outcome::Failed(format!("could not start: {e}"));
    }
    let bus = pipeline.bus().expect("a pipeline has a bus");
    let started = Instant::now();
    let outcome = loop {
        if stop.load(Ordering::Relaxed) {
            break Outcome::Stopped;
        }
        if let Some(msg) = bus.timed_pop(gst::ClockTime::from_mseconds(200)) {
            use gst::MessageView;
            match msg.view() {
                MessageView::Eos(_) => {
                    break if is_live(target) { Outcome::Failed("the stream ended".into()) } else { Outcome::Ended };
                }
                // GStreamer's errors name elements and the problem, not the credentials.
                MessageView::Error(e) => break Outcome::Failed(e.error().to_string()),
                _ => {}
            }
        }
        // A stream that sends nothing for `stall`, from its start or its last frame, has stalled.
        let last = health.last_frame_ms.load(Ordering::Relaxed);
        let quiet = if health.state() == State::Up && last > 0 {
            Duration::from_millis(now_ms().saturating_sub(last))
        } else {
            started.elapsed()
        };
        if quiet > how.stall {
            break Outcome::Failed(format!("no frame for {:.0} s", quiet.as_secs_f64()));
        }
    };
    if shared && matches!(outcome, Outcome::Stopped) {
        finish(&pipeline, &bus);
    }
    let _ = pipeline.set_state(gst::State::Null);
    outcome
}

/// End a shared pipeline cleanly when it is stopped: an end of stream down every branch,
/// so the recorder closes its open segment whole. Waits at most 3 s for it.
/// BT.601 luma of one RGB pixel, in integers: `(77 R + 150 G + 29 B + 128) >> 8`.
#[inline]
pub fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((77 * r as u32 + 150 * g as u32 + 29 * b as u32 + 128) >> 8) as u8
}

/// The [`crate::light::chroma`] score of a packed RGB frame: its BT.601 chroma, 2 x 2 subsampled
/// as a 4:2:0 decoder gives it, so a colour camera scores as its NV12 stream would.
pub fn chroma_of_rgb(rgb: &[u8], width: usize, height: usize) -> f32 {
    use crate::light::{chroma, Chroma};
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let mut uv = vec![128u8; cw * ch * 2];
    for cy in 0..ch {
        for cx in 0..cw {
            let i = ((2 * cy).min(height - 1) * width + (2 * cx).min(width - 1)) * 3;
            let (r, g, b) = (rgb[i] as i32, rgb[i + 1] as i32, rgb[i + 2] as i32);
            // studio-swing Cb / Cr (BT.601), as the decoder's planes would hold them
            let u = (128 + ((-38 * r - 74 * g + 112 * b + 128) >> 8)).clamp(0, 255);
            let v = (128 + ((112 * r - 94 * g - 18 * b + 128) >> 8)).clamp(0, 255);
            uv[(cy * cw + cx) * 2] = u as u8;
            uv[(cy * cw + cx) * 2 + 1] = v as u8;
        }
    }
    chroma(&Chroma::Interleaved { plane: &uv, stride: cw * 2, width: cw, height: ch })
}

/// The [`crate::light::chroma`] score of a decoded frame, if it has colour planes.
fn chroma_of(frame: &gst_video::VideoFrameRef<&gst::BufferRef>, info: &gst_video::VideoInfo) -> Option<f32> {
    use crate::light::{chroma, Chroma};
    use gst_video::VideoFormat as F;
    let (cw, ch) = ((info.width() as usize).div_ceil(2), (info.height() as usize).div_ceil(2));
    let stride = |i: usize| frame.plane_stride()[i] as usize;
    match info.format() {
        F::Nv12 | F::Nv21 => {
            let plane = frame.plane_data(1).ok()?;
            Some(chroma(&Chroma::Interleaved { plane, stride: stride(1), width: cw, height: ch }))
        }
        F::I420 | F::Yv12 => {
            // YV12 has V before U; the score weighs both alike, so the order does not matter.
            let (u, v) = (frame.plane_data(1).ok()?, frame.plane_data(2).ok()?);
            Some(chroma(&Chroma::Planar { u, u_stride: stride(1), v, v_stride: stride(2), width: cw, height: ch }))
        }
        _ => None,
    }
}

fn finish(pipeline: &gst::Pipeline, bus: &gst::Bus) {
    if !pipeline.send_event(gst::event::Eos::new()) {
        return;
    }
    let _ = bus.timed_pop_filtered(gst::ClockTime::from_seconds(3), &[gst::MessageType::Eos, gst::MessageType::Error]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reconnect_continues_the_segment_numbers() {
        let mut r = [0u8; 8];
        getrandom::fill(&mut r).unwrap();
        let d = std::env::temp_dir().join(format!("tsb-seg-{}", u64::from_le_bytes(r)));
        let pattern = format!("{}/gate/%05d.mkv", d.display());
        assert_eq!(next_index(&pattern).unwrap(), 0); // and the folder is made
        for i in [0, 1, 7] {
            std::fs::write(d.join(format!("gate/{i:05}.mkv")), b"x").unwrap();
        }
        std::fs::write(d.join("gate/notes.txt"), b"x").unwrap();
        assert_eq!(next_index(&pattern).unwrap(), 8);
    }

    #[test]
    fn camera_names_are_safe_in_paths() {
        assert_eq!(safe("gate/../../etc"), "gate_.._.._etc");
        assert_eq!(safe("Dock 3"), "Dock_3");
    }
}
