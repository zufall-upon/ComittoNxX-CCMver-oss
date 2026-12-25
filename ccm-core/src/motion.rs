//! Light motion (軽量アニメ) for the Android viewer.
//!
//! The analysis is ComiColorMate's shared light mode: ccm-motion-core and ccm-motion-ort,
//! copied unchanged from the Windows app v0.4.0 (crates/, MIT). Stage 1 finds faces with the
//! LBP cascade (no model); stage 2 runs the INT8 RT-DETR (640 or 1280 px) through ONNX Runtime,
//! plus the expression tagger (wd-tagger INT8) and the lettering detector (Koharu 768 INT8)
//! when those are switched on. Every stage gives the same "SCENE … | P calm … | S pop …"
//! lines the Windows app draws from.
//!
//! Flow:
//! - `submit` is called by ImageColorize.cpp with the page scaled for the screen, still gray,
//!   just before it is colorized. Only the luminance is kept (also for a later re-analysis
//!   when the setting changes), and the page joins a small queue.
//! - One worker thread analyses the queue, nearest page to the one on screen first, and waits
//!   while a page is being colorized so the colors come first. Results are kept on disk
//!   (text, some tens of KB per page) and in memory for the last pages. The extra models are
//!   opened only when switched on, one by one, the first time a page needs them.
//! - `draw` warps the page the viewer has just drawn into its screen bitmap, per frame, as the
//!   Windows app's SceneRender (window_motion.rs v0.4.0): heads rotate about a pivot and bodies
//!   shift with soft weights, heads slide along held bars (head_slide), lower bodies thrust
//!   along their axis (shaft_bob) or bob at the hips (hip_bob), lettering pops, hops or shakes.
//!   Only the parts that move are computed.
use crate::{log, LOG_DEBUG, LOG_INFO, LOG_WARN, ORT_LIB};
use ccm_motion_core::frame::{Area, Frame};
use ccm_motion_core::{analyze_motion, LbpFaces, Models, PeopleDetector, Timings, Tuning};
use ccm_motion_ort::{Device, Placement};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub const RT_640: &str = "rtdetr-640-int8.onnx";
pub const RT_1280: &str = "rtdetr-1280-int8.onnx";
/// 人物640を2つに分けたもの。前半（backbone・encoder、計算の約9割）は LiteRT（GPU、だめなら CPU）、
/// 後半（decoder）は ONNX Runtime の CPU。重みは FP16。INT8版は ONNX Runtime 1.22 の
/// XNNPACK/NNAPI が読み込みで落ち、NNAPI のFP16版は GPU の準備が時間切れになった（Pixel 7 Pro）。
pub const RT_640_ENC: &str = "rtdetr-640-enc.tfl";
pub const RT_640_DEC: &str = "rtdetr-640-dec.onnx";
/// Expression tagger (SmilingWolf wd-convnext-tagger-v3, Apache-2.0) as a LiteRT model
/// (NHWC 448, BGR 0..255; rewritten so FP16 does not overflow, weights FP16). v0.4.1: replaces
/// the wd-swinv2 INT8 ONNX so it can run on the GPU (CPU: LiteRT's XNNPACK). Same tag list.
pub const TAGGER: &str = "wd-convnext.tfl";
pub const TAGS: &str = "selected_tags.csv";
/// Lettering and onomatopoeia (Koharu layout RF-DETR, Apache-2.0), 768 px INT8.
pub const LETTERS: &str = "koharu-layout-768-int8.onnx";
/// v0.4.1: the same Koharu split for the GPU: the backbone (DINOv2 and projector, FP32 graph
/// with FP16 weights, LayerNorm inputs scaled so FP16 does not overflow) on LiteRT's GPU, and
/// the decoder (FP16 weights, FP32 math) on ONNX Runtime's CPU. Used only when the GPU trial
/// passed; otherwise the INT8 graph above.
pub const LETTERS_ENC: &str = "koharu-768-enc.tfl";
pub const LETTERS_DEC: &str = "koharu-768-dec.onnx";

/// The lettering detector as loaded: the INT8 graph on ONNX Runtime, or the GPU split.
trait LetterModel: ccm_motion_core::sfx::LetterDetector + Placement {
    fn as_detector(&mut self) -> &mut dyn ccm_motion_core::sfx::LetterDetector;
}
impl<T: ccm_motion_core::sfx::LetterDetector + Placement> LetterModel for T {
    fn as_detector(&mut self) -> &mut dyn ccm_motion_core::sfx::LetterDetector {
        self
    }
}

/// Pages kept in memory (gray copies for re-analysis, and analysed scenes).
const KEEP_PAGES: usize = 12;
const QUEUE_MAX: usize = 6;
/// Notes ("why a person did not move") written to the log per analysed page.
const NOTES_PER_PAGE: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    Lbp,
    Rt640,
    Rt1280,
}

impl Mode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Mode::Lbp,
            2 => Mode::Rt640,
            3 => Mode::Rt1280,
            _ => Mode::Off,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Mode::Off => "オフ",
            Mode::Lbp => "段階1",
            Mode::Rt640 => "段階2・640",
            Mode::Rt1280 => "段階2・1280",
        }
    }
    /// `label` for the screen.
    fn shown(self) -> String {
        match self {
            Mode::Off => tr!("オフ", "off", "关"),
            Mode::Lbp => tr!("段階1", "stage 1", "阶段1"),
            Mode::Rt640 => tr!("段階2・640", "stage 2 · 640", "阶段2・640"),
            Mode::Rt1280 => tr!("段階2・1280", "stage 2 · 1280", "阶段2・1280"),
        }
    }
    fn tag(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Lbp => "lbp",
            Mode::Rt640 => "rt640",
            Mode::Rt1280 => "rt1280",
        }
    }
    fn stage2(self) -> bool {
        matches!(self, Mode::Rt640 | Mode::Rt1280)
    }
}

// ---------------------------------------------------------------- options

/// head_slide / shaft_bob / hip_bob_aggressive, as the Windows settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Extra {
    /// Only where the detector is sure of the person.
    Auto,
    On,
    Off,
}

impl Extra {
    fn code(self) -> char {
        match self {
            Extra::Auto => 'a',
            Extra::On => '1',
            Extra::Off => '0',
        }
    }
    fn parse(c: char) -> Option<Self> {
        Some(match c {
            'a' => Extra::Auto,
            '1' => Extra::On,
            '0' => Extra::Off,
            _ => return None,
        })
    }
}

/// Repeat choices: "once", then the Windows app's five paces (start offset between panels
/// and rest between loops, seconds). The last one loops every panel on its own.
const PACES: [(f32, f32); 5] = [(0.35, 4.0), (0.35, 1.5), (0.18, 0.4), (0.06, 0.0), (0.25, 0.0)];
const CONTINUOUS: u8 = 5;
/// Largest character scale: 控えめ / ふつう / 大きめ.
const SIZES: [f32; 3] = [1.6, 2.5, 4.0];
/// Size steps of the three extra modes: 小 / 普 / 大.
const MODE_SIZES: [f32; 3] = [0.6, 1.0, 1.5];
const HEAD: usize = 0;
const SHAFT: usize = 1;
const HIP: usize = 2;

/// Everything a reader can change, saved by the app as "key=value;..." (the keys of the
/// Windows app's motion profile). Thresholds are percent.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Opts {
    pub expressions: bool,
    pub sfx: bool,
    pub extras: [Extra; 3],
    pub extra_sizes: [u8; 3],
    pub face: u8,
    pub face_in_body: u8,
    pub body: u8,
    pub head_up: u8,
    pub auto_score: u8,
    /// 0 = once; 1..=5 = repeat at PACES[n - 1].
    pub frequency: u8,
    pub size: u8,
    pub speed: u32,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            expressions: true,
            sfx: true,
            extras: [Extra::Auto; 3],
            extra_sizes: [1; 3],
            // The Windows v0.4.0 defaults ("lean towards moving too much", 2026-12-13).
            face: 30,
            face_in_body: 30,
            body: 40,
            head_up: 30,
            auto_score: 45,
            // Android keeps looping at "多め" as before (the reader looks at one page a while).
            frequency: 3,
            size: 1,
            speed: 100,
        }
    }
}

impl Opts {
    /// Unknown keys and bad values keep their defaults.
    pub fn parse(text: &str) -> Self {
        let mut o = Self::default();
        for part in text.split(';') {
            let Some((k, v)) = part.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            let num = |max: u32| v.parse::<u32>().ok().filter(|n| *n <= max);
            let extra = |slot: usize, o: &mut Self| {
                let mut chars = v.chars();
                if let Some(m) = chars.next().and_then(Extra::parse) {
                    o.extras[slot] = m;
                }
                if let Some(s) = chars.next().and_then(|c| c.to_digit(10)) {
                    o.extra_sizes[slot] = s.min(2) as u8;
                }
            };
            match k {
                "x" => o.expressions = v != "0",
                "sfx" => o.sfx = v != "0",
                "h" => extra(HEAD, &mut o),
                "sh" => extra(SHAFT, &mut o),
                "hp" => extra(HIP, &mut o),
                "fs" => o.face = num(100).map_or(o.face, |n| n as u8),
                "fb" => o.face_in_body = num(100).map_or(o.face_in_body, |n| n as u8),
                "bs" => o.body = num(100).map_or(o.body, |n| n as u8),
                "hu" => o.head_up = num(100).map_or(o.head_up, |n| n as u8),
                "as" => o.auto_score = num(100).map_or(o.auto_score, |n| n as u8),
                "f" => o.frequency = num(5).map_or(o.frequency, |n| n as u8),
                "s" => o.size = num(2).map_or(o.size, |n| n as u8),
                "sp" => o.speed = num(400).filter(|n| *n >= 25).unwrap_or(o.speed),
                _ => {}
            }
        }
        o
    }

    pub fn encode(&self) -> String {
        let e = |i: usize| format!("{}{}", self.extras[i].code(), self.extra_sizes[i]);
        format!(
            "x={};sfx={};h={};sh={};hp={};fs={};fb={};bs={};hu={};as={};f={};s={};sp={}",
            u8::from(self.expressions),
            u8::from(self.sfx),
            e(HEAD),
            e(SHAFT),
            e(HIP),
            self.face,
            self.face_in_body,
            self.body,
            self.head_up,
            self.auto_score,
            self.frequency,
            self.size,
            self.speed
        )
    }

    /// What changes the analysis (part of the saved result's key). Drawing options
    /// (frequency, size, speed, extra sizes) apply at once without a new analysis.
    fn analysis_tag(&self, mode: Mode) -> String {
        if !mode.stage2() {
            return String::new();
        }
        format!(
            "x{}s{}h{}sh{}hp{}f{}fb{}b{}u{}a{}",
            u8::from(self.expressions),
            u8::from(self.sfx),
            self.extras[HEAD].code(),
            self.extras[SHAFT].code(),
            self.extras[HIP].code(),
            self.face,
            self.face_in_body,
            self.body,
            self.head_up,
            self.auto_score
        )
    }

    fn tuning(&self, mode: Mode) -> Tuning {
        if !mode.stage2() {
            // Stage 1 finds faces only: the light defaults of the Windows check tool.
            return Tuning { head_up: 0.30, ..Tuning::default() };
        }
        let f = |v: u8| f32::from(v) / 100.;
        let on = |e: Extra| e != Extra::Off;
        let auto = |e: Extra| e == Extra::Auto;
        Tuning {
            face_score: f(self.face),
            face_in_body: f(self.face_in_body),
            body_score: f(self.body),
            other_score: 0.35,
            head_up: f(self.head_up),
            closeup_retry: true,
            retry_hint: 0.2,
            head_aggressive: on(self.extras[HEAD]),
            shaft: on(self.extras[SHAFT]),
            hip: on(self.extras[HIP]),
            head_auto: auto(self.extras[HEAD]),
            shaft_auto: auto(self.extras[SHAFT]),
            hip_auto: auto(self.extras[HIP]),
            auto_score: f(self.auto_score),
            // As the Windows light session: more outlined people per panel, and a mouth
            // prop is looked for even behind a clear expression.
            join_limit: 4,
            mouth_always: true,
        }
    }

    fn size_limit(&self) -> f32 {
        SIZES[usize::from(self.size).min(2)]
    }
    fn extra_size(&self, which: usize) -> f32 {
        MODE_SIZES[usize::from(self.extra_sizes[which]).min(2)]
    }
}

// ---------------------------------------------------------------- kinds

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Calm,
    Happy,
    Surprised,
    Angry,
    Sad,
    Nervous,
    Flushed,
    Twitch,
    Shy,
    Laugh,
    /// A head on a straw or stick held in the mouth: it slides along it (head_slide).
    Straw,
    /// A held bar the head travels along, or a lower body along its axis (shaft_bob),
    /// or, with no shaft, a lower body that sways.
    IceBar,
    /// A bar cut off by the panel edge.
    SlideBar,
    /// Hips with no axis found: they bob up and down.
    HipBob,
    // Lettering.
    Pop,
    Hop,
    Shake,
}

impl Kind {
    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "calm" => Kind::Calm,
            "happy" => Kind::Happy,
            "surprised" => Kind::Surprised,
            "angry" => Kind::Angry,
            "sad" => Kind::Sad,
            "nervous" => Kind::Nervous,
            "flushed" => Kind::Flushed,
            "twitch" => Kind::Twitch,
            "shy" => Kind::Shy,
            "laugh" => Kind::Laugh,
            "straw" | "sip" => Kind::Straw,
            "ice_bar" => Kind::IceBar,
            "slide_bar" => Kind::SlideBar,
            "hip_bob" => Kind::HipBob,
            "pop" => Kind::Pop,
            "hop" => Kind::Hop,
            "shake" => Kind::Shake,
            _ => return None,
        })
    }
    fn expression(self) -> bool {
        matches!(
            self,
            Kind::Calm | Kind::Happy | Kind::Surprised | Kind::Angry | Kind::Sad | Kind::Nervous | Kind::Flushed | Kind::Twitch | Kind::Shy | Kind::Laugh
        )
    }
    fn bar(self) -> bool {
        matches!(self, Kind::IceBar | Kind::SlideBar)
    }
    /// Seconds at speed 1×, as Kind::length in panel_motion.rs v0.4.0.
    fn length(self) -> f32 {
        match self {
            Kind::Calm | Kind::Sad => 2.8,
            Kind::Nervous => 1.5,
            Kind::Flushed => 2.4,
            Kind::Happy => 2.0,
            Kind::Twitch => 0.95,
            Kind::Shy => 2.3,
            Kind::Laugh => 1.75,
            Kind::Straw | Kind::IceBar | Kind::SlideBar | Kind::HipBob => 2.0,
            Kind::Surprised | Kind::Angry => 1.2,
            Kind::Pop | Kind::Shake => 0.65,
            Kind::Hop => 0.7,
        }
    }
}

// ---------------------------------------------------------------- state

struct Gray {
    key: u64,
    w: usize,
    h: usize,
    luma: Arc<Vec<u8>>,
    used: u64,
}

struct Job {
    slot: (i32, i32),
    /// The page's content (gray pixels); `key` adds the mode and the analysis options.
    content: u64,
    key: u64,
    w: usize,
    h: usize,
    luma: Arc<Vec<u8>>,
    gen: u64,
    /// Stage 2: the people-only pass is done and shown; the expressions and lettering wait
    /// behind the people-only pass of the other pages in the queue.
    quick_done: bool,
    /// The quick pass's detections and time, reused by the later full pass.
    memo: Vec<(u64, ccm_motion_core::Detections)>,
    fine_memo: Vec<(u64, ccm_motion_core::Detections)>,
    quick_ms: f64,
}

/// Which queued job runs next: the shown page first (either pass), then the people-only pass of
/// the nearest pages, then the remaining expressions and lettering, nearest first.
fn rank(j: &Job, current: i32) -> i64 {
    if j.slot.0 == current {
        0
    } else if !j.quick_done {
        1 + i64::from(distance(j.slot.0, current))
    } else {
        1_000_000 + i64::from(distance(j.slot.0, current))
    }
}

#[derive(Default, Clone)]
struct Stats {
    count: u32,
    sum_ms: f64,
    cached: u32,
    last_ms: f64,
    last_cached: bool,
    last_people: usize,
    last_panels: usize,
    last_page: i32,
    /// Parts of the last new analysis (ms): people, expressions, lettering.
    last_detect: f64,
    last_tag: f64,
    last_letters: f64,
}

struct St {
    mode: Mode,
    opts: Opts,
    threads: i32,
    /// XNNPACK in front of the CPU provider for the motion models (falls back to CPU).
    /// Which models may use XNNPACK (XNN_* bits); the app sets a bit only after a trial run of
    /// that model with XNNPACK passed in a separate process.
    xnnpack: u8,
    model_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    /// Bumped when the book or the setting changes; older jobs and results are dropped.
    gen: u64,
    queue: Vec<Job>,
    /// (page, half) of the job being analysed.
    working: Option<((i32, i32), u64)>,
    gray: HashMap<(i32, i32), Gray>,
    results: HashMap<(i32, i32), (Arc<PageMotion>, u64)>,
    /// When the motion of a page first could play (the viewer's t_ms), so it starts
    /// from the beginning even when the analysis came after the page appeared.
    shown: HashMap<(i32, i32), (u64, i64)>,
    current: i32,
    worker: bool,
    tick: u64,
    stats: Stats,
    error: Option<String>,
    /// Model loading times, for the status line ("人物1.2秒・表情3.4秒…").
    loads: Vec<(String, f64)>,
    /// Full-pass keys asked again by `lookup` (once each, so a failing page does not loop).
    retried: std::collections::HashSet<u64>,
}

fn st() -> MutexGuard<'static, St> {
    static ST: OnceLock<Mutex<St>> = OnceLock::new();
    ST.get_or_init(|| {
        Mutex::new(St {
            mode: Mode::Off,
            opts: Opts::default(),
            threads: 4,
            xnnpack: 0,
            model_dir: None,
            cache_dir: None,
            gen: 1,
            queue: Vec::new(),
            working: None,
            gray: HashMap::new(),
            results: HashMap::new(),
            shown: HashMap::new(),
            current: 0,
            worker: false,
            tick: 0,
            stats: Stats::default(),
            error: None,
            loads: Vec::new(),
            retried: std::collections::HashSet::new(),
        })
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

/// Set while the GPU診断 measures (no new analysis starts, so its times are not shared with ours).
static PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_paused(on: bool) {
    PAUSED.store(on, std::sync::atomic::Ordering::Relaxed);
    wake().notify_all();
}

/// A page is being analysed right now.
pub fn working() -> bool {
    st().working.is_some()
}

fn wake() -> &'static Condvar {
    static CV: Condvar = Condvar::new();
    &CV
}

// ---------------------------------------------------------------- settings

pub fn set_model_dir(dir: Option<PathBuf>) {
    let mut s = st();
    if s.model_dir != dir {
        s.model_dir = dir;
        requeue(&mut s);
    }
}

/// Mode, ONNX Runtime threads, and the folder for analysed pages (None: memory only).
pub fn configure(mode: Mode, threads: i32, xnnpack: u8, cache_dir: Option<PathBuf>) {
    let mut s = st();
    let changed = s.mode != mode || s.threads != threads.clamp(1, 8) || s.xnnpack != xnnpack;
    s.mode = mode;
    s.threads = threads.clamp(1, 8);
    s.xnnpack = xnnpack;
    if let Some(d) = &cache_dir {
        let _ = std::fs::create_dir_all(d);
    }
    s.cache_dir = cache_dir;
    if changed {
        s.stats = Stats::default();
        s.error = None;
        s.loads.clear();
        requeue(&mut s);
        drop(s);
        log(LOG_INFO, &format!("動き: {}、スレッド{}、{}", mode.label(), threads.clamp(1, 8), xnn_label(xnnpack)));
    }
}

/// The reader's motion options ("x=1;sfx=1;h=a1;…"). Analysis options make pages be
/// analysed again (or read from their own saved results); drawing options apply at once.
/// GPU precision of the expression model (0 FP16, 1 FP16 storage with FP32 math, 2 FP32): the one
/// its GPU trial matched with ("tp=" in the options from Java). Adreno 610 (Tab P11) was off by
/// 0.16 at FP16, 12-15.
pub static TAGGER_GPU_PRECISION: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn set_options(text: &str) {
    for part in text.split(';') {
        if let Some(v) = part.trim().strip_prefix("tp=") {
            let p = v.trim().parse::<i32>().unwrap_or(0).clamp(0, 2);
            TAGGER_GPU_PRECISION.store(p, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let opts = Opts::parse(text);
    let mut s = st();
    if s.opts == opts {
        return;
    }
    let reanalyse = s.opts.analysis_tag(s.mode) != opts.analysis_tag(s.mode);
    s.opts = opts;
    if reanalyse {
        s.stats = Stats::default();
        requeue(&mut s);
    }
    drop(s);
    log(LOG_INFO, &format!("動きの設定: {}{}", opts.encode(), if reanalyse { "（解析し直す）" } else { "" }));
}

pub fn options() -> Opts {
    st().opts
}

/// Drops results (the setting changed) and queues the pages still held in gray again.
fn requeue(s: &mut St) {
    s.gen += 1;
    s.results.clear();
    s.shown.clear();
    s.queue.clear();
    if s.mode == Mode::Off {
        return;
    }
    let gen = s.gen;
    let (mode, opts) = (s.mode, s.opts);
    let jobs: Vec<Job> = s
        .gray
        .iter()
        .map(|(slot, g)| Job { slot: *slot, content: g.key, key: page_key(g.key, mode, &opts), w: g.w, h: g.h, luma: g.luma.clone(), gen, quick_done: false, memo: Vec::new(), fine_memo: Vec::new(), quick_ms: 0. })
        .collect();
    for j in jobs {
        push(s, j);
    }
}

/// The saved motion was deleted: results in memory go too, and the pages still held are
/// analysed again.
pub fn forget_results() {
    let mut s = st();
    s.retried.clear();
    requeue(&mut s);
}

/// 「このページを解析し直す」: deletes the saved motion of the page (every pass) and analyses it again.
pub fn redo_page(page: i32) {
    let mut s = st();
    let (mode, opts) = (s.mode, s.opts);
    let quick = Opts { expressions: false, sfx: false, ..opts };
    let dir = s.cache_dir.clone();
    let slots: Vec<(i32, i32)> = s.gray.keys().filter(|k| k.0 == page).copied().collect();
    for slot in &slots {
        let content = s.gray[slot].key;
        for key in [page_key(content, mode, &opts), page_key(content, mode, &quick)] {
            if let Some(d) = dir.as_deref() {
                let _ = std::fs::remove_file(cache_path(d, key));
            }
            s.retried.remove(&key);
        }
        s.results.remove(slot);
        s.shown.remove(slot);
    }
    if mode == Mode::Off {
        return;
    }
    let gen = s.gen;
    for slot in slots {
        let g = &s.gray[&slot];
        let job = Job { slot, content: g.key, key: page_key(g.key, mode, &opts), w: g.w, h: g.h, luma: g.luma.clone(), gen, quick_done: false, memo: Vec::new(), fine_memo: Vec::new(), quick_ms: 0. };
        push(&mut s, job);
    }
}

/// Another book: forget everything about the pages of the previous one.
pub fn clear_book() {
    let mut s = st();
    s.gray.clear();
    s.results.clear();
    s.shown.clear();
    s.queue.clear();
    s.gen += 1;
}

// ---------------------------------------------------------------- submit

/// 1 while the viewer shows pages turned 90° clockwise (ComittoNxX 疑似横画面 / pseland):
/// the scaled pages it hands over are then rotated, and are turned back upright here.
static ROTATED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_rotated(on: bool) {
    ROTATED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// v4: tall pages read beside themselves, one picture's overlapping panels as one (Windows v0.6.0).
fn page_key(content: u64, mode: Mode, opts: &Opts) -> u64 {
    let k = crate::cache::fnv(crate::cache::fnv(content, b"motion-v4"), mode.tag().as_bytes());
    crate::cache::fnv(k, opts.analysis_tag(mode).as_bytes())
}

/// `px` is the gray page scaled for the screen (RGBA, R lowest), shown as (page, half).
pub fn submit(px: &[u8], w: usize, h: usize, stride: usize, page: i32, half: i32) {
    if st().mode == Mode::Off || w < 64 || h < 64 {
        return;
    }
    // Upright size and luminance (a turned page: buffer (bx, by) shows upright (by, H-1-bx)).
    let rotated = ROTATED.load(std::sync::atomic::Ordering::Relaxed);
    let (bw, bh) = (w, h);
    let (w, h) = if rotated { (bh, bw) } else { (bw, bh) };
    let mut luma = vec![0u8; w * h];
    let mut lf = vec![0f32; w * h];
    for by in 0..bh {
        let row = &px[by * stride..by * stride + bw * 4];
        for bx in 0..bw {
            let p = &row[bx * 4..bx * 4 + 3];
            let v = (u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114 + 500) / 1000;
            let (ux, uy) = if rotated { (by, h - 1 - bx) } else { (bx, by) };
            luma[uy * w + ux] = v as u8;
            lf[uy * w + ux] = v as f32 / 255.;
        }
    }
    let content = crate::cache::key(&lf, w, h, crate::cache::fnv(0, format!("{w}x{h}").as_bytes()));
    drop(lf);
    let luma = Arc::new(luma);
    let slot = (page, half);
    let mut s = st();
    if s.mode == Mode::Off {
        return;
    }
    s.tick += 1;
    let tick = s.tick;
    s.gray.insert(slot, Gray { key: content, w, h, luma: luma.clone(), used: tick });
    trim_gray(&mut s);
    let key = page_key(content, s.mode, &s.opts);
    if s.results.get(&slot).is_some_and(|(r, _)| r.key == key) || s.working == Some((slot, key)) {
        return;
    }
    let gen = s.gen;
    push(&mut s, Job { slot, content, key, w, h, luma, gen, quick_done: false, memo: Vec::new(), fine_memo: Vec::new(), quick_ms: 0. });
}

fn trim_gray(s: &mut St) {
    while s.gray.len() > KEEP_PAGES {
        let current = s.current;
        let Some(far) = s.gray.iter().max_by_key(|(k, g)| ((k.0 - current).abs(), u64::MAX - g.used)).map(|(k, _)| *k) else {
            break;
        };
        s.gray.remove(&far);
    }
}

fn push(s: &mut St, job: Job) {
    s.queue.retain(|j| j.slot != job.slot);
    s.queue.push(job);
    while s.queue.len() > QUEUE_MAX {
        let current = s.current;
        if let Some(i) = s.queue.iter().enumerate().max_by_key(|(_, j)| distance(j.slot.0, current)).map(|(i, _)| i) {
            s.queue.remove(i);
        }
    }
    if !s.worker {
        s.worker = true;
        if std::thread::Builder::new().name("ccm-motion".into()).spawn(worker).is_err() {
            s.worker = false;
        }
    }
    wake().notify_all();
}

/// Pages ahead of the shown one come before pages behind it.
fn distance(page: i32, current: i32) -> i32 {
    if page >= current {
        (page - current) * 2
    } else {
        (current - page) * 2 + 1
    }
}

// ---------------------------------------------------------------- worker

/// The models of one setting. The tagger and the lettering detector are opened only when
/// switched on, and only once a page needs them (one model at a time, so the reader's first
/// page waits for the people detector alone when the others are off).
struct Loaded {
    mode: Mode,
    threads: i32,
    /// Which models may use XNNPACK (XNN_* bits); the app sets a bit only after a trial run of
    /// that model with XNNPACK passed in a separate process.
    xnnpack: u8,
    dir: Option<PathBuf>,
    // Models drop before anything else; the runtime library is never unloaded.
    letters: Option<Box<dyn LetterModel>>,
    tagger: Option<CnxTagger>,
    detector: Box<dyn PeopleDetector>,
    /// The 1280 detector for a second look at pages where the 640 one found nobody (it scores
    /// clean, thin-lined pages low). Opened on first need, on CPU.
    fine: Option<Box<dyn PeopleDetector>>,
    fine_tried: bool,
    letters_tried: bool,
    tagger_tried: bool,
}

fn worker() {
    let mut loaded: Option<Loaded> = None;
    loop {
        let job = {
            let mut s = st();
            loop {
                if !s.queue.is_empty() && !PAUSED.load(std::sync::atomic::Ordering::Relaxed) {
                    let current = s.current;
                    let i = s
                        .queue
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, j)| rank(j, current))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let job = s.queue.remove(i);
                    s.working = Some((job.slot, job.key));
                    break job;
                }
                s.working = None;
                s = wake().wait_timeout(s, Duration::from_millis(500)).map(|r| r.0).unwrap_or_else(|e| e.into_inner().0);
            }
        };
        // Colors first: wait while a page is being colorized (at most 20 s). The shown page
        // does not wait (the colouring then is mostly the read-ahead of other pages).
        let wait = Instant::now();
        let shown = st().current == job.slot.0;
        while !shown && crate::colorize_busy() && wait.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(80));
            if st().gen != job.gen {
                break;
            }
        }
        let (mode, opts, threads, xnnpack, model_dir, cache_dir, gen) = {
            let s = st();
            (s.mode, s.opts, s.threads, s.xnnpack, s.model_dir.clone(), s.cache_dir.clone(), s.gen)
        };
        if gen != job.gen || mode == Mode::Off {
            continue;
        }
        // Stage 2 with expressions or lettering: people first (a page moves within about a
        // second), then the same page again with the extra models, reusing the detections.
        let quick = Opts { expressions: false, sfx: false, ..opts };
        let staged = mode.stage2() && (opts.expressions || opts.sfx);
        let full = cache_dir.as_deref().and_then(|d| load_lines(d, job.key));
        if let Some(lines) = full {
            publish(&job, job.key, lines, Timings::default(), Vec::new(), 0., true, mode);
            continue;
        }
        let ready = loaded.as_ref().is_some_and(|l| l.mode == mode && l.threads == threads && l.xnnpack == xnnpack && l.dir == model_dir);
        if !ready {
            loaded = None;
            let t0 = Instant::now();
            match open_detector(mode, threads, xnnpack, model_dir.as_deref()) {
                Ok((d, on)) => {
                    let ms = t0.elapsed().as_secs_f64() * 1000.;
                    st().loads = vec![(tr!("人物{on}", "people{on}", "人物{on}"), ms)];
                    log(LOG_INFO, &format!("動き: {} を読み込んだ（{:.1}秒、{}）", mode.label(), ms / 1000., device_name(on)));
                    loaded = Some(Loaded { mode, threads, xnnpack, dir: model_dir.clone(), letters: None, tagger: None, detector: d, fine: None, fine_tried: false, letters_tried: false, tagger_tried: false });
                }
                Err(e) => {
                    log(LOG_WARN, &tr!("動き: 人物検出を読み込めません: {e}", "Motion: cannot load the person detector: {e}", "动作: 无法加载人物检测: {e}"));
                    st().error = Some(e);
                    continue;
                }
            }
        }
        let l = loaded.as_mut().expect("loaded");
        let mut job = job;
        let mut memo = std::mem::take(&mut job.memo);
        // the 1280 second look's detections, kept so the later pass does not run 1280 again
        let mut fine_memo = std::mem::take(&mut job.fine_memo);
        let mut quick_detect_ms = job.quick_ms;
        if staged && !job.quick_done {
            let key1 = page_key(job.content, mode, &quick);
            match cache_dir.as_deref().and_then(|d| load_lines(d, key1)) {
                Some(lines) => publish(&job, key1, lines, Timings::default(), Vec::new(), 0., true, mode),
                None => {
                    let t0 = Instant::now();
                    // the shown page gets its second look at once; other pages in the later pass
                    let shown_now = st().current == job.slot.0;
                    match analyze_people(&job, l, &mut memo, &mut fine_memo, mode, &quick, shown_now) {
                        Ok((lines, timings, notes, _)) => {
                            quick_detect_ms = timings.detect_ms;
                            if let Some(d) = cache_dir.as_deref() {
                                save_lines(d, key1, &lines);
                            }
                            publish(&job, key1, lines, timings, notes, t0.elapsed().as_secs_f64() * 1000., false, mode);
                        }
                        Err(e) if e == YIELDED => {
                            // v0.4.1: not a failure (the reader turned the page); no red mark
                            log(LOG_DEBUG, &format!("動き p{}: 表示中のページに順番を譲った", job.slot.0 + 1));
                            continue;
                        }
                        Err(e) => {
                            log(LOG_WARN, &tr!("動き解析に失敗 page={}: {e}", "Motion analysis failed page={}: {e}", "动作分析失败 page={}: {e}", job.slot.0));
                            st().error = Some(e);
                            continue;
                        }
                    }
                }
            }
            if st().gen != job.gen {
                continue;
            }
            // Other pages still wait for their people: put the slow part of this one behind them
            // (the shown page goes on at once).
            let mut s = st();
            if s.current != job.slot.0 && s.queue.iter().any(|j| !j.quick_done) {
                job.quick_done = true;
                job.memo = memo;
                job.fine_memo = fine_memo;
                job.quick_ms = quick_detect_ms;
                s.queue.retain(|j| j.slot != job.slot);
                s.queue.push(job);
                continue;
            }
        }
        open_extras(l, &opts);
        let t0 = Instant::now();
        let result = analyze_people(&job, l, &mut memo, &mut fine_memo, mode, &opts, true);
        note_fallbacks(l);
        if matches!(&result, Err(e) if e == YIELDED) {
            // v0.4.1: the reader turned the page; this one goes on after the shown page
            log(LOG_DEBUG, &format!("動き p{}: 表示中のページに順番を譲った（あとで続き）", job.slot.0 + 1));
            let mut s = st();
            if s.gen == job.gen {
                job.quick_done = true;
                job.memo = memo;
                job.fine_memo = fine_memo;
                job.quick_ms = quick_detect_ms;
                s.queue.retain(|j| j.slot != job.slot);
                s.queue.push(job);
            }
            continue;
        }
        match result {
            Ok((lines, mut timings, notes, complete)) => {
                // The people came from the quick pass (reused here): show that time.
                if timings.detect_ms < 1. {
                    timings.detect_ms = quick_detect_ms;
                }
                if complete {
                    if let Some(d) = cache_dir.as_deref() {
                        save_lines(d, job.key, &lines);
                    }
                }
                publish(&job, job.key, lines, timings, notes, t0.elapsed().as_secs_f64() * 1000., false, mode);
            }
            Err(e) => {
                log(LOG_WARN, &tr!("動き解析に失敗 page={}: {e}", "Motion analysis failed page={}: {e}", "动作分析失败 page={}: {e}", job.slot.0));
                st().error = Some(e);
            }
        }
    }
}

/// Makes a page's analysis drawable and logs it. `key` is the key of this result (the quick
/// first pass has its own).
#[allow(clippy::too_many_arguments)]
fn publish(job: &Job, key: u64, lines: Lines, timings: Timings, notes: Vec<String>, ms: f64, from_cache: bool, mode: Mode) {
    let people = lines.people;
    let panels = lines.panels.len();
    let mut built = build(&lines, key, job.w, job.h, mode);
    built.people = people;
    built.partial = key != job.key;
    if people == 0 {
        built.why = Some(if from_cache {
            tr!("保存した結果", "saved result", "已保存的结果")
        } else {
            notes.first().map(|n| short_why(n)).unwrap_or_default()
        });
    }
    let motion = Arc::new(built);
    let parts = motion.parts();
    let first = key != job.key;
    let mut s = st();
    if s.gen != job.gen {
        return;
    }
    s.tick += 1;
    let tick = s.tick;
    s.results.insert(job.slot, (motion, tick));
    while s.results.len() > KEEP_PAGES {
        let current = s.current;
        let Some(far) = s.results.iter().max_by_key(|(k, (_, u))| ((k.0 - current).abs(), u64::MAX - u)).map(|(k, _)| *k) else {
            break;
        };
        s.results.remove(&far);
    }
    let st_ = &mut s.stats;
    if from_cache {
        st_.cached += 1;
    } else if !first {
        st_.count += 1;
        st_.sum_ms += ms;
        st_.last_detect = timings.detect_ms;
        st_.last_tag = timings.tag_ms;
        st_.last_letters = timings.letters_ms;
    }
    st_.last_ms = ms;
    st_.last_cached = from_cache;
    st_.last_people = people;
    st_.last_panels = panels;
    st_.last_page = job.slot.0;
    s.error = None;
    drop(s);
    let detail = if from_cache {
        "（保存から）".to_string()
    } else {
        format!("（人物{:.0}ms 表情{:.0}ms 擬音{:.0}ms）", timings.detect_ms, timings.tag_ms, timings.letters_ms)
    };
    log(
        LOG_DEBUG,
        &format!(
            "動き解析{} page={} {}×{} {} {:.0}ms 人{} 動くコマ{} {}{}",
            if first { "（先に人物だけ）" } else { "" },
            job.slot.0,
            job.w,
            job.h,
            mode.label(),
            ms,
            people,
            panels,
            parts,
            detail
        ),
    );
    // Nobody on a page near the one shown: keep the reason in ccm-diag.txt too (pages far
    // ahead are left out, as reading ahead through the book would fill the file).
    if people == 0 && !first && (job.slot.0 - current_page()).abs() <= 2 {
        if let Some(why) = notes.first() {
            crate::diag(&format!("動き p{}: {why}", job.slot.0 + 1));
        }
    }
    for note in notes.iter().take(NOTES_PER_PAGE) {
        log(LOG_INFO, &format!("動き p{}: {note}", job.slot.0 + 1));
    }
    if notes.len() > NOTES_PER_PAGE {
        log(LOG_INFO, &format!("動き p{}: ほか{}件", job.slot.0 + 1, notes.len() - NOTES_PER_PAGE));
    }
}

/// Free memory the system reports (MB), or None where /proc/meminfo is unreadable.
fn mem_available_mb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb / 1024)
}

/// The lettering detector briefly needs about 600 MB (host measurement, 768 px INT8).
const LETTERS_FREE_MB: u64 = 900;

/// Remembers the detector's answers for one page, so the second pass (with expressions and
/// lettering) does not run the people detector again.
struct Memo<'a> {
    inner: &'a mut dyn PeopleDetector,
    seen: &'a mut Vec<(u64, ccm_motion_core::Detections)>,
}

impl PeopleDetector for Memo<'_> {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn finds_layout(&self) -> bool {
        self.inner.finds_layout()
    }
    fn detect(&mut self, page: &ccm_motion_core::frame::Luma) -> Result<ccm_motion_core::Detections, String> {
        let key = crate::cache::fnv(crate::cache::fnv(0, format!("{}x{}", page.w, page.h).as_bytes()), &page.px);
        if let Some((_, d)) = self.seen.iter().find(|(k, _)| *k == key) {
            return Ok(d.clone());
        }
        let d = self.inner.detect(page)?;
        self.seen.push((key, d.clone()));
        Ok(d)
    }
}

/// v0.4.1: the error of a pass that gave way to the shown page (the job goes back in the queue).
const YIELDED: &str = "表示中のページに順番を譲った";

/// A page that is no longer shown gives way when the shown page has a job waiting.
fn should_yield(page: i32) -> bool {
    let s = st();
    s.current != page && s.queue.iter().any(|j| j.slot.0 == s.current)
}

struct YieldTagger<'a> {
    inner: &'a mut dyn ccm_motion_core::expression::Tagger,
    page: i32,
    yielded: &'a std::cell::Cell<bool>,
}

impl ccm_motion_core::expression::Tagger for YieldTagger<'_> {
    fn scores(&mut self, crops: &[ccm_motion_core::img::Rgb], names: &[&str]) -> Result<Vec<ccm_motion_core::expression::Scores>, String> {
        if self.yielded.get() || should_yield(self.page) {
            self.yielded.set(true);
            return Err(YIELDED.into());
        }
        self.inner.scores(crops, names)
    }
}

struct YieldLetters<'a> {
    inner: &'a mut dyn ccm_motion_core::sfx::LetterDetector,
    page: i32,
    yielded: &'a std::cell::Cell<bool>,
}

impl ccm_motion_core::sfx::LetterDetector for YieldLetters<'_> {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn detect(&mut self, page: &ccm_motion_core::img::Rgb) -> Result<ccm_motion_core::sfx::Letters, String> {
        if self.yielded.get() || should_yield(self.page) {
            self.yielded.set(true);
            return Err(YIELDED.into());
        }
        self.inner.detect(page)
    }
}

/// "" for CPU, "·XNNPACK" / "·NNAPI" when that provider took the model (for the status line).
fn device_tag(d: Device) -> &'static str {
    match d {
        Device::Xnnpack => "·XNNPACK",
        Device::Nnapi => "·NNAPI",
        _ => "",
    }
}

/// XNNPACK bits of `configure`: the people detector, the expression tagger, the lettering
/// detector.
pub const XNN_PEOPLE: u8 = 1;
pub const XNN_TAGGER: u8 = 2;
pub const XNN_LETTERS: u8 = 4;
/// A model bit shifted left by this: that model runs on NNAPI (GPU / NPU) instead of XNNPACK.
/// Per model, so a model that crashed on NNAPI can keep XNNPACK while the others use NNAPI.
pub const XNN_NNAPI_SHIFT: u8 = 3;

fn xnn_label(mask: u8) -> String {
    if mask & 7 == 0 {
        return "CPU標準".into();
    }
    let names: Vec<String> = [(XNN_PEOPLE, "人物"), (XNN_TAGGER, "表情"), (XNN_LETTERS, "擬音")]
        .iter()
        .filter(|(b, _)| mask & b != 0)
        // 人物640・表情・擬音は、NNAPI のビット = GPU（LiteRT）の試しが通った
        .map(|(b, n)| format!("{n} {}", if mask & (b << XNN_NNAPI_SHIFT) != 0 { "GPU" } else { "XNNPACK" }))
        .collect();
    names.join("・")
}

fn device_name(tag: &str) -> &'static str {
    match tag {
        "" => "CPU標準",
        "·NNAPI" => "NNAPI",
        "·GPU" => "GPU（LiteRT）",
        "·LiteRT" => "CPU（LiteRT）",
        _ => "XNNPACK",
    }
}

fn wanted(xnnpack: u8, bit: u8) -> Device {
    if xnnpack & bit != 0 {
        if xnnpack & (bit << XNN_NNAPI_SHIFT) != 0 {
            Device::Nnapi
        } else {
            Device::Xnnpack
        }
    } else {
        Device::Cpu
    }
}

/// Logs a model that left XNNPACK for the CPU provider while it ran.
fn note_fallbacks(l: &mut Loaded) {
    if let Some(e) = l.letters.as_mut().and_then(|k| k.take_fallback()) {
        log(LOG_WARN, &tr!("動き: 擬音モデルはXNNPACKで動かないのでCPU標準に戻した: {e}", "Motion: the sound effect model does not run with XNNPACK, back to the standard CPU: {e}", "动作: 拟声词模型无法用XNNPACK运行，已改回标准CPU: {e}"));
    }
}

fn open_detector(mode: Mode, threads: i32, xnnpack: u8, model_dir: Option<&Path>) -> Result<(Box<dyn PeopleDetector>, &'static str), String> {
    match mode {
        Mode::Off => Err("off".into()),
        Mode::Lbp => {
            let mut d = LbpFaces::new();
            d.threads = threads.clamp(1, 8) as usize;
            Ok((Box::new(d), ""))
        }
        Mode::Rt640 | Mode::Rt1280 => {
            let dir = model_dir.ok_or_else(|| tr!("モデル準備中", "Preparing the models", "正在准备模型"))?;
            let (file, size) = if mode == Mode::Rt640 { (RT_640, 640) } else { (RT_1280, 1280) };
            // 640は、GPU の試しが通ったとき（NNAPI のビットで渡る）だけ LiteRT GPU（前半）+ ONNX Runtime（後半）。
            // それ以外は ONNX Runtime の INT8（LiteRT の CPU より速い）。
            if mode == Mode::Rt640
                && wanted(xnnpack, XNN_PEOPLE) == Device::Nnapi
                && dir.join(RT_640_ENC).is_file()
                && dir.join(RT_640_DEC).is_file()
                && crate::litert::available()
            {
                let open = || -> Result<ccm_motion_ort::RtDetrSplit, String> {
                    let enc = crate::litert::LiteRtModel::open(&dir.join(RT_640_ENC), true, threads)?;
                    if enc.mixed {
                        return Err(tr!("全部はGPUで開けない", "Cannot run entirely on the GPU", "无法完全在GPU上运行"));
                    }
                    ccm_motion_ort::RtDetrSplit::open(ORT_LIB, &dir.join(RT_640_DEC), Box::new(enc), threads, true)
                };
                match open() {
                    Ok(mut r) => {
                        r.threshold = 0.1;
                        return Ok((Box::new(r), "·GPU"));
                    }
                    Err(e) => log(LOG_WARN, &tr!("動き: 人物検出はGPUで開けないのでCPUで動かす: {e}", "Motion: the person detector cannot use the GPU, so the CPU is used: {e}", "动作: 人物检测无法使用GPU，改用CPU: {e}")),
                }
            }
            let device = Device::Cpu;
            let path = dir.join(file);
            if !path.is_file() {
                return Err(tr!("{file} がありません", "{file} is missing", "缺少 {file}"));
            }
            let mut r = ccm_motion_ort::RtDetr::open_on(ORT_LIB, &path, size, threads, true, device)?;
            if let Some(e) = r.take_fallback() {
                log(LOG_WARN, &tr!("動き: 人物検出はXNNPACKで開けないのでCPU標準で動かす: {e}", "Motion: the person detector cannot use XNNPACK, so the standard CPU is used: {e}", "动作: 人物检测无法使用XNNPACK，改用标准CPU: {e}"));
            }
            // Keep weak candidates; Tuning decides what is used (as the Windows light session).
            r.threshold = 0.1;
            let tag = device_tag(r.device());
            Ok((Box::new(r), tag))
        }
    }
}

/// Opens the expression tagger and the lettering detector when switched on (stage 2 only),
/// and lets them go when switched off. A model that cannot be opened is skipped with a note.
fn open_extras(l: &mut Loaded, opts: &Opts) {
    let stage2 = l.mode.stage2();
    if !(stage2 && opts.expressions) {
        l.tagger = None;
        l.tagger_tried = false;
    }
    if !(stage2 && opts.sfx) {
        l.letters = None;
        l.letters_tried = false;
    }
    let Some(dir) = l.dir.clone() else { return };
    if stage2 && opts.expressions && !l.tagger_tried {
        l.tagger_tried = true;
        let t0 = Instant::now();
        // GPU の試しが通ったとき（NNAPI のビットで渡る）だけ GPU。だめなら LiteRT の CPU。
        let gpu = wanted(l.xnnpack, XNN_TAGGER) == Device::Nnapi;
        let mut opened = CnxTagger::open(&dir, gpu, l.threads);
        if gpu {
            if let Err(e) = &opened {
                log(LOG_WARN, &tr!("動き: 表情はGPUで開けないのでCPUで動かす: {e}", "Motion: expressions cannot use the GPU, so the CPU is used: {e}", "动作: 表情无法使用GPU，改用CPU: {e}"));
                opened = CnxTagger::open(&dir, false, l.threads);
            }
        }
        match opened {
            Ok(t) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.;
                let tag = if t.model.on_gpu() { "·GPU" } else { "·LiteRT" };
                st().loads.push((tr!("表情{tag}", "expressions{tag}", "表情{tag}"), ms));
                log(LOG_INFO, &format!("動き: 表情（wd-convnext）を読み込んだ（{:.1}秒、{}）", ms / 1000., device_name(tag)));
                l.tagger = Some(t);
            }
            Err(e) => log(LOG_WARN, &tr!("動き: 表情モデルを読み込めないので表情なしで続ける: {e}", "Motion: cannot load the expression model, going on without it: {e}", "动作: 无法加载表情模型，将不使用表情继续: {e}")),
        }
    }
    if stage2 && opts.sfx && !l.letters_tried {
        l.letters_tried = true;
        let t0 = Instant::now();
        // v0.4.1: GPU の試しが通っていれば（NNAPI のビットで渡る）、前半を LiteRT の GPU で
        if wanted(l.xnnpack, XNN_LETTERS) == Device::Nnapi {
            match open_letters_gpu(&dir, l.threads) {
                Ok(k) => {
                    let ms = t0.elapsed().as_secs_f64() * 1000.;
                    st().loads.push((tr!("擬音·GPU", "sound effects·GPU", "拟声词·GPU"), ms));
                    log(LOG_INFO, &format!("動き: 擬音（Koharu 768、前半GPU）を読み込んだ（{:.1}秒、GPU（LiteRT）＋後半CPU）", ms / 1000.));
                    l.letters = Some(Box::new(k));
                }
                Err(e) => log(LOG_WARN, &tr!("動き: 擬音はGPUで開けないのでCPUで動かす: {e}", "Motion: sound effects cannot use the GPU, so the CPU is used: {e}", "动作: 拟声词无法使用GPU，改用CPU: {e}")),
            }
        }
        if l.letters.is_none() {
            let device = match wanted(l.xnnpack, XNN_LETTERS) {
                // NNAPI のビットは GPU の意味。CPU に戻すときは CPU標準（XNNPACK の試しの結果は本体に届いていない）
                Device::Nnapi => Device::Cpu,
                d => d,
            };
            let t0 = Instant::now();
            match ccm_motion_ort::Koharu::open_on(ORT_LIB, &dir.join(LETTERS), l.threads, true, device) {
                Ok(mut k) => {
                    let ms = t0.elapsed().as_secs_f64() * 1000.;
                    if let Some(e) = k.take_fallback() {
                        log(LOG_WARN, &tr!("動き: 擬音モデルはXNNPACKで開けないのでCPU標準で動かす: {e}", "Motion: the sound effect model cannot use XNNPACK, so the standard CPU is used: {e}", "动作: 拟声词模型无法使用XNNPACK，改用标准CPU: {e}"));
                    }
                    let tag = device_tag(k.device());
                    st().loads.push((tr!("擬音{tag}", "sound effects{tag}", "拟声词{tag}"), ms));
                    log(LOG_INFO, &format!("動き: 擬音（Koharu 768 INT8）を読み込んだ（{:.1}秒、{}）", ms / 1000., device_name(tag)));
                    l.letters = Some(Box::new(k));
                }
                Err(e) => log(LOG_WARN, &tr!("動き: 擬音モデルを読み込めないので擬音なしで続ける: {e}", "Motion: cannot load the sound effect model, going on without it: {e}", "动作: 无法加载拟声词模型，将不使用拟声词继续: {e}")),
            }
        }
    }
}

/// 擬音の前半（LiteRT の GPU、全部 GPU に載るときだけ）と後半（ONNX Runtime の CPU）。
fn open_letters_gpu(dir: &Path, threads: i32) -> Result<ccm_motion_ort::KoharuSplit, String> {
    if !dir.join(LETTERS_ENC).is_file() || !dir.join(LETTERS_DEC).is_file() {
        return Err(tr!("GPU用の擬音モデルがない", "The sound effect model for the GPU is missing", "缺少GPU用的拟声词模型"));
    }
    if !crate::litert::available() {
        return Err("LiteRT is not set up".into());
    }
    let enc = crate::litert::LiteRtModel::open(&dir.join(LETTERS_ENC), true, threads)?;
    if enc.mixed {
        return Err(tr!("全部はGPUで開けない", "Cannot run entirely on the GPU", "无法完全在GPU上运行"));
    }
    ccm_motion_ort::KoharuSplit::open(ORT_LIB, &dir.join(LETTERS_DEC), Box::new(enc), threads, true)
}

/// What the analysis gave, in page pixels: per moving panel its area and SCENE line.
struct Lines {
    people: usize,
    panels: Vec<(Area, String)>,
}

/// The last value: every model that was asked for ran (false when lettering was skipped for
/// lack of memory; such a result is not saved).
fn analyze(job: &Job, l: &mut Loaded, memo: &mut Vec<(u64, ccm_motion_core::Detections)>, mode: Mode, opts: &Opts) -> Result<(Lines, Timings, Vec<String>, bool), String> {
    let mut rgb = vec![0u8; job.w * job.h * 3];
    for (i, v) in job.luma.iter().enumerate() {
        rgb[i * 3] = *v;
        rgb[i * 3 + 1] = *v;
        rgb[i * 3 + 2] = *v;
    }
    let frame = Frame { width: job.w as u32, height: job.h as u32, rgb };
    let tuning = opts.tuning(mode);
    let mut complete = true;
    // v0.4.1: the expressions and lettering of a page that is no longer shown give way to the
    // shown page (checked before each model run; the job goes back in the queue).
    let yielded = std::cell::Cell::new(false);
    let page = job.slot.0;
    let mut tagger = None;
    let mut letters = None;
    if mode.stage2() && opts.expressions {
        if let Some(t) = l.tagger.as_mut() {
            tagger = Some(YieldTagger { inner: t, page, yielded: &yielded });
        }
    }
    if mode.stage2() && opts.sfx {
        if let Some(k) = l.letters.as_mut() {
            match mem_available_mb() {
                Some(free) if free < LETTERS_FREE_MB => {
                    log(LOG_WARN, &tr!("動き p{}: 空きメモリが{free}MBしかないので、このページの擬音は飛ばす", "Motion p{}: only {free} MB of memory is free, so sound effects on this page are skipped", "动作 p{}: 可用内存只有{free}MB，跳过此页的拟声词", job.slot.0 + 1));
                    complete = false;
                }
                _ => letters = Some(YieldLetters { inner: k.as_detector(), page, yielded: &yielded }),
            }
        }
    }
    let mut models = Models::default();
    models.tagger = tagger.as_mut().map(|t| t as &mut dyn ccm_motion_core::expression::Tagger);
    models.letters = letters.as_mut().map(|k| k as &mut dyn ccm_motion_core::sfx::LetterDetector);
    let mut detector = Memo { inner: l.detector.as_mut(), seen: memo };
    let scene = analyze_motion(&frame, &mut detector, &mut models, &tuning);
    if yielded.get() {
        return Err(YIELDED.into());
    }
    let scene = scene?;
    let people: usize = scene.panels.iter().map(|p| p.characters.len()).sum();
    let panels = scene.panels.iter().filter_map(|p| p.line.clone().map(|l| (p.panel, l))).collect();
    let mut notes: Vec<String> = scene.panels.iter().flat_map(|p| p.notes.iter().cloned()).collect();
    if people == 0 {
        let why = no_people_reason(memo, opts, scene.panels.len());
        notes.insert(0, why);
    }
    Ok((Lines { people, panels }, scene.timings, notes, complete))
}

/// Free memory needed to open the 1280 detector for a second look.
const FINE_FREE_MB: u64 = 700;

/// `analyze`, and at 640 a second look with the 1280 detector when nobody was found: the 640
/// model scores some clear figures (thin lines, light tones) just under the thresholds. The
/// fine detections go into `memo`, so the later pass with expressions reuses them.
fn analyze_people(
    job: &Job,
    l: &mut Loaded,
    memo: &mut Vec<(u64, ccm_motion_core::Detections)>,
    fine_memo: &mut Vec<(u64, ccm_motion_core::Detections)>,
    mode: Mode,
    opts: &Opts,
    allow_fine: bool,
) -> Result<(Lines, Timings, Vec<String>, bool), String> {
    let first = analyze(job, l, memo, mode, opts)?;
    if mode != Mode::Rt640 || first.0.people > 0 {
        return Ok(first);
    }
    // v0.4.1: the second look (CPU, slow) of a page that is not shown waits for the later pass,
    // and gives way when the shown page is waiting.
    if !allow_fine {
        return Ok(first);
    }
    if should_yield(job.slot.0) {
        return Err(YIELDED.into());
    }
    if l.fine.is_none() {
        if l.fine_tried {
            return Ok(first);
        }
        if mem_available_mb().is_some_and(|free| free < FINE_FREE_MB) {
            return Ok(first);
        }
        l.fine_tried = true;
        // v0.4.1: the 1280 is an optional download ("動き・1280（比べる用）"); without it there is
        // no second look, and that is not an error (it showed a red mark for good, 12-15 P11)
        if l.dir.as_deref().is_some_and(|d| !d.join(RT_1280).is_file()) {
            log(LOG_INFO, "動き: 人物0のページの見直し（1280）は、動き・1280を入れていないので使わない");
            return Ok(first);
        }
        let t0 = Instant::now();
        match open_detector(Mode::Rt1280, l.threads, 0, l.dir.as_deref()) {
            Ok((d, _)) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.;
                log(LOG_INFO, &format!("動き: 人物0のページを見直す1280を読み込んだ（{:.1}秒）", ms / 1000.));
                st().loads.push((tr!("見直し", "second look", "复查"), ms));
                l.fine = Some(d);
            }
            Err(e) => {
                log(LOG_WARN, &tr!("動き: 見直し用の1280を開けない: {e}", "Motion: cannot open the 1280 model for a second look: {e}", "动作: 无法打开复查用的1280模型: {e}"));
                return Ok(first);
            }
        }
    }
    let mut fine = l.fine.take().expect("fine");
    std::mem::swap(&mut l.detector, &mut fine);
    let second = analyze(job, l, fine_memo, Mode::Rt640, opts);
    std::mem::swap(&mut l.detector, &mut fine);
    l.fine = Some(fine);
    let (lines, mut timings, mut notes, complete) = second?;
    timings.detect_ms += first.1.detect_ms;
    log(LOG_DEBUG, &format!("動き p{}: 640で人物0 → 1280で見直して人{}", job.slot.0 + 1, lines.people));
    if lines.people > 0 {
        *memo = fine_memo.clone();
        notes.insert(0, "640で人物0、1280で見直し".into());
    }
    Ok((lines, timings, notes, complete))
}

/// The status-line form of `no_people_reason`: best scores against the thresholds.
fn short_why(note: &str) -> String {
    if note.contains("呼ばれていない") {
        tr!("検出が動いていない", "the detector did not run", "检测未运行")
    } else if note.contains("見つけていない") {
        tr!("候補なし", "nobody found", "没有候选")
    } else if let (Some(a), Some(b)) = (note.find("候補 "), note.find("、しきい値")) {
        let thr = note[b + "、".len()..].split("より").next().unwrap_or("");
        crate::lang::scores(&format!("{} / {thr}", &note[a + "候補 ".len()..b].replace("・コマ枠", " コマ枠")))
    } else {
        String::new()
    }
}

/// Why a page has nobody to move: what the detector saw against the thresholds.
fn no_people_reason(memo: &[(u64, ccm_motion_core::Detections)], opts: &Opts, panels: usize) -> String {
    let (mut faces, mut bodies, mut frames) = (0usize, 0usize, 0usize);
    let (mut best_face, mut best_body) = (0f32, 0f32);
    for (_, d) in memo {
        faces += d.faces.len();
        bodies += d.bodies.len();
        frames += d.frames.len();
        best_face = d.faces.iter().map(|(s, _)| *s).fold(best_face, f32::max);
        best_body = d.bodies.iter().map(|(s, _)| *s).fold(best_body, f32::max);
    }
    let thresholds = format!("しきい値 顔{:.2} 体{:.2}", f32::from(opts.face) / 100., f32::from(opts.body) / 100.);
    if memo.is_empty() {
        format!("人物なし（人物検出が呼ばれていない。コマ{panels}）")
    } else if faces == 0 && bodies == 0 {
        format!("人物なし（モデルが顔も体も見つけていない。コマ枠{frames}件・{thresholds}）")
    } else {
        format!(
            "人物なし（候補 顔{faces}件 最高{best_face:.2}・体{bodies}件 最高{best_body:.2}・コマ枠{frames}件、{thresholds}より低いか、コマの外）"
        )
    }
}

fn cache_path(dir: &Path, key: u64) -> PathBuf {
    dir.join(format!("{key:016x}.txt"))
}

fn load_lines(dir: &Path, key: u64) -> Option<Lines> {
    let lines = parse_lines(dir, key)?;
    crate::note_key(b'm', key);
    Some(lines)
}

fn parse_lines(dir: &Path, key: u64) -> Option<Lines> {
    let text = std::fs::read_to_string(cache_path(dir, key)).ok()?;
    let mut it = text.lines();
    let head: Vec<&str> = it.next()?.split_ascii_whitespace().collect();
    if head.first() != Some(&"CCMM1") {
        return None;
    }
    let people = head.get(1)?.parse().ok()?;
    let mut panels = Vec::new();
    for l in it {
        let (area, line) = l.split_once('\t')?;
        let v: Vec<u32> = area.split_ascii_whitespace().filter_map(|s| s.parse().ok()).collect();
        let [x, y, w, h] = v[..] else { return None };
        panels.push((Area { x, y, w, h }, line.to_string()));
    }
    Some(Lines { people, panels })
}

fn save_lines(dir: &Path, key: u64, lines: &Lines) {
    let mut text = format!("CCMM1 {}\n", lines.people);
    for (a, l) in &lines.panels {
        text += &format!("{} {} {} {}\t{}\n", a.x, a.y, a.w, a.h, l.replace(['\n', '\t'], " "));
    }
    let tmp = dir.join(format!("{key:016x}.tmp"));
    if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, cache_path(dir, key)).is_ok() {
        crate::note_key(b'm', key);
    }
    trim_dir(dir, 1500);
}

/// Keeps the newest `keep` files (a page is some tens of KB: the rig weights as hex).
fn trim_dir(dir: &Path, keep: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort();
    for (_, p) in &files[..files.len() - keep] {
        let _ = std::fs::remove_file(p);
    }
}

// ---------------------------------------------------------------- scenes

/// Weights over an area: `cols x rows` cells (panel_motion.rs Shape v0.4.0).
struct Shape {
    cols: usize,
    rows: usize,
    cells: Vec<u8>,
}

impl Shape {
    /// One bit per cell, most significant bit first (lettering).
    fn parse_bits(cols: &str, rows: &str, hex: &str) -> Option<Self> {
        let (cols, rows) = Self::size(cols, rows)?;
        let count = cols * rows;
        if hex.len() != count.div_ceil(4) {
            return None;
        }
        let mut cells = Vec::with_capacity(count + 3);
        for ch in hex.chars() {
            let nibble = ch.to_digit(16)?;
            for bit in (0..4).rev() {
                cells.push(if nibble >> bit & 1 == 1 { 255 } else { 0 });
            }
        }
        cells.truncate(count);
        Some(Self { cols, rows, cells })
    }
    /// One byte per cell, two hex digits each (rigs).
    fn parse_bytes(cols: &str, rows: &str, hex: &str) -> Option<Self> {
        let (cols, rows) = Self::size(cols, rows)?;
        let count = cols * rows;
        if hex.len() != count * 2 || !hex.is_ascii() {
            return None;
        }
        let cells = (0..count).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()).collect::<Option<Vec<_>>>()?;
        Some(Self { cols, rows, cells })
    }
    fn size(cols: &str, rows: &str) -> Option<(usize, usize)> {
        let cols: usize = cols.parse().ok()?;
        let rows: usize = rows.parse().ok()?;
        (cols > 0 && rows > 0 && cols <= 2048 && rows <= 2048).then_some((cols, rows))
    }
    /// Bilinear coverage in [0, 1] at a relative position in the area.
    fn coverage(&self, u: f32, v: f32) -> f32 {
        if !(0. ..=1.).contains(&u) || !(0. ..=1.).contains(&v) {
            return 0.;
        }
        let (cols, rows) = (self.cols as i64, self.rows as i64);
        let x = u * self.cols as f32 - 0.5;
        let y = v * self.rows as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let at = |cx: i64, cy: i64| {
            if cx < 0 || cy < 0 || cx >= cols || cy >= rows {
                0.
            } else {
                self.cells[(cy * cols + cx) as usize] as f32 / 255.
            }
        };
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = at(x0, y0) * (1. - fx) + at(x0 + 1, y0) * fx;
        let bottom = at(x0, y0 + 1) * (1. - fx) + at(x0 + 1, y0 + 1) * fx;
        top * (1. - fy) + bottom * fy
    }
    fn grid(&self, w: usize, h: usize) -> Vec<f32> {
        let mut g = vec![0f32; w * h];
        for yy in 0..h {
            let v = (yy as f32 + 0.5) / h as f32;
            for xx in 0..w {
                g[yy * w + xx] = self.coverage((xx as f32 + 0.5) / w as f32, v).clamp(0., 1.);
            }
        }
        g
    }
}

fn to_u8(v: &[f32]) -> Vec<u8> {
    v.iter().map(|x| (x.clamp(0., 1.) * 255.).round() as u8).collect()
}

/// Capsule around a drawn shaft, in page pixels (window_motion.rs StickGuard): pixels near it
/// may move only by part of their distance to it, so the shaft is never pulled into a face.
#[derive(Clone, Copy, Debug)]
struct Guard {
    mouth: (f32, f32),
    axis: (f32, f32),
    length: f32,
    radius: f32,
    bounds: (f32, f32, f32, f32),
}

impl Guard {
    /// `mouth`/`tip` are rig-local; `rect` is the rig in page pixels (x, y, w, h).
    fn new(mouth: (i32, i32), tip: (i32, i32), radius: u32, rect: (usize, usize, usize, usize), bar: bool) -> Self {
        let m = (rect.0 as f32 + mouth.0 as f32, rect.1 as f32 + mouth.1 as f32);
        let t = (rect.0 as f32 + tip.0 as f32, rect.1 as f32 + tip.1 as f32);
        let (dx, dy) = (t.0 - m.0, t.1 - m.1);
        let full = dx.hypot(dy);
        let axis = (dx / full, dy / full);
        let mut length = full;
        if bar {
            // A panel that crops the handle: anchor the visible end at the rig's edge.
            for (pos, dir, extent) in [(mouth.0, axis.0, rect.2), (mouth.1, axis.1, rect.3)] {
                if dir > 0. {
                    length = length.min((extent as f32 - 1. - pos as f32) / dir);
                }
                if dir < 0. {
                    length = length.min(-(pos as f32) / dir);
                }
            }
        }
        let radius = radius as f32 + 1.5;
        Self { mouth: m, axis, length, radius, bounds: (m.0.min(t.0) - radius, m.1.min(t.1) - radius, m.0.max(t.0) + radius, m.1.max(t.1) + radius) }
    }
    fn clearance(&self, x: f32, y: f32, reach: f32) -> f32 {
        let (l, t, r, b) = self.bounds;
        if x + reach < l || x - reach > r || y + reach < t || y - reach > b {
            return f32::INFINITY;
        }
        let (x, y) = (x - self.mouth.0, y - self.mouth.1);
        let along = (x * self.axis.0 + y * self.axis.1).clamp(0., self.length);
        (x - along * self.axis.0).hypot(y - along * self.axis.1) - self.radius
    }
    fn limit(&self, x: f32, y: f32, dx: &mut f32, dy: &mut f32) {
        let clearance = self.clearance(x, y, 2. * (dx.abs() + dy.abs()));
        if clearance == f32::INFINITY {
            return;
        }
        let allowed = (0.65 * clearance).max(0.);
        let travel = *dx * *dx + *dy * *dy;
        if travel > allowed * allowed {
            let k = allowed / travel.sqrt();
            *dx *= k;
            *dy *= k;
        }
    }
}

/// One character, in page pixels, with head and body weights per pixel (0..255).
struct Puppet {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    head: Vec<u8>,
    body: Vec<u8>,
    empty_body: bool,
    pivot: (f32, f32),
    scale: f32,
    kind: Kind,
    also: Option<Kind>,
    /// Seconds after the panel starts.
    delay: f32,
    stick: Option<Guard>,
    /// Rig-local (x, y, w, h) that a frame can move.
    active: (usize, usize, usize, usize),
}

/// Lettering lifted off the page and moved (pop / hop / shake).
struct Decal {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    alpha: Vec<f32>,
    kind: Kind,
    delay: f32,
    /// Pixels on a held shaft that stay as they are.
    fixed: Vec<usize>,
    /// The lettering's area as last seen (it changes once the page is colored) and the
    /// same with the lettering filled in from around it.
    base: Mutex<Option<DecalBase>>,
}

/// (checksum of the area, the area, the area with the lettering filled in).
type DecalBase = (u64, Vec<u8>, Vec<u8>);

struct Panel {
    puppets: Vec<Puppet>,
    decals: Vec<Decal>,
    /// Held shafts (not bars) that pixels must keep clear of.
    sticks: Vec<Guard>,
    /// Seconds at speed 1×.
    duration: f32,
}

pub struct PageMotion {
    key: u64,
    w: usize,
    h: usize,
    mode: Mode,
    panels: Vec<Panel>,
    /// People the analysis found (for the status line).
    people: usize,
    /// The quick first pass (people only); expressions and lettering are still coming.
    partial: bool,
    /// Why nobody was found (short, for the status line), when `people` is 0.
    why: Option<String>,
}

impl PageMotion {
    /// People, the kinds of motion (head sway, hip_bob, …) and the number of lettering decals.
    fn summary(&self) -> (usize, Vec<String>, usize) {
        let mut kinds: Vec<String> = Vec::new();
        for pp in self.panels.iter().flat_map(|p| &p.puppets) {
            for k in std::iter::once(format!("{:?}", pp.kind)).chain(pp.also.map(|a| format!("{a:?}"))) {
                let k = k.to_lowercase();
                if !kinds.contains(&k) {
                    kinds.push(k);
                }
            }
        }
        let decals = self.panels.iter().map(|p| p.decals.len()).sum();
        (self.people, kinds, decals)
    }

    fn parts(&self) -> String {
        let p: usize = self.panels.iter().map(|p| p.puppets.len()).sum();
        let d: usize = self.panels.iter().map(|p| p.decals.len()).sum();
        let mut kinds: Vec<String> = Vec::new();
        for pp in self.panels.iter().flat_map(|p| &p.puppets) {
            let k = format!("{:?}{}", pp.kind, pp.also.map(|a| format!("+{a:?}")).unwrap_or_default()).to_lowercase();
            if !kinds.contains(&k) {
                kinds.push(k);
            }
        }
        format!("人形{p} 擬音{d} [{}]", kinds.join(","))
    }
}

/// Extends the head weights into their surroundings with a bounded slope, so a head sliding
/// along a bar leaves room without doubling its outline (window_motion.rs).
fn soften_head_boundary(head: &mut [f32], width: usize, travel: f32) {
    if width == 0 || head.len() < width {
        return;
    }
    let falloff = 1. / (2. * travel).max(1.);
    for row in head.chunks_exact_mut(width) {
        for x in 1..width {
            row[x] = row[x].max(row[x - 1] - falloff);
        }
        for x in (0..width - 1).rev() {
            row[x] = row[x].max(row[x + 1] - falloff);
        }
    }
    for i in width..head.len() {
        head[i] = head[i].max(head[i - width] - falloff);
    }
    for i in (0..head.len() - width).rev() {
        head[i] = head[i].max(head[i + width] - falloff);
    }
}

fn active_box(head: &[u8], body: &[u8], w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if head[i] as u32 + body[i] as u32 >= 1 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        (0, 0, 0, 0)
    } else {
        (x0, y0, x1 - x0, y1 - y0)
    }
}

/// One panel's SCENE line, as panel_motion.rs Scene::parse: a part that does not parse drops
/// the whole panel (the Windows app does the same). `origin` is the scene area's top left in
/// page pixels.
fn parse_panel(line: &str, origin: (usize, usize), page_w: usize, page_h: usize) -> Option<Panel> {
    let rest = line.strip_prefix("SCENE ")?;
    let (head, spec) = rest.split_once('|')?;
    let v: Vec<usize> = head.split_ascii_whitespace().filter_map(|s| s.parse().ok()).collect();
    let [ux, uy, sw, sh] = v[..] else { return None };
    let (ox, oy) = (origin.0 + ux, origin.1 + uy);
    let rect = |x: &str, y: &str, w: &str, h: &str| -> Option<(usize, usize, usize, usize)> {
        let (x, y, w, h): (usize, usize, usize, usize) = (x.parse().ok()?, y.parse().ok()?, w.parse().ok()?, h.parse().ok()?);
        (w >= 2 && h >= 2 && x + w <= sw && y + h <= sh && ox + x + w <= page_w && oy + y + h <= page_h).then_some((ox + x, oy + y, w, h))
    };
    let mut panel = Panel { puppets: Vec::new(), decals: Vec::new(), sticks: Vec::new(), duration: 0. };
    let mut letters = Vec::new();
    for part in spec.split('|').map(str::trim).filter(|p| !p.is_empty()) {
        let f: Vec<&str> = part.split_ascii_whitespace().collect();
        match f.as_slice() {
            ["P", kind, x, y, w, h, cols, rows, head, body, px, py, scale, delay, extra @ ..] => {
                let (kind, also) = match kind.split_once('+') {
                    Some((k, a)) => (Kind::parse(k)?, Some(Kind::parse(a)?)),
                    None => (Kind::parse(kind)?, None),
                };
                if also.is_some_and(|a| !kind.bar() || !a.expression()) {
                    return None;
                }
                if !(kind.expression() || matches!(kind, Kind::Straw | Kind::IceBar | Kind::SlideBar | Kind::HipBob)) {
                    return None;
                }
                let r = rect(x, y, w, h)?;
                let stick = match (kind, extra) {
                    (Kind::IceBar, []) => None,
                    (Kind::Straw | Kind::IceBar | Kind::SlideBar, [mx, my, tx, ty, radius]) => {
                        let mouth = (mx.parse::<i32>().ok()?, my.parse::<i32>().ok()?);
                        let tip = (tx.parse::<i32>().ok()?, ty.parse::<i32>().ok()?);
                        let radius = radius.parse::<u32>().ok()?;
                        if mouth.0 < 0 || mouth.0 as usize >= r.2 || mouth.1 < 0 || mouth.1 as usize >= r.3 || mouth == tip || radius == 0 {
                            return None;
                        }
                        Some((mouth, tip, radius))
                    }
                    (Kind::IceBar, _) => None,
                    (Kind::Straw | Kind::SlideBar, _) => return None,
                    (_, []) => None,
                    _ => return None,
                };
                let hs = Shape::parse_bytes(cols, rows, head)?;
                let bs = Shape::parse_bytes(cols, rows, body)?;
                let pivot: (i32, i32) = (px.parse().ok()?, py.parse().ok()?);
                let scale = scale.parse::<u32>().ok()?.min(400) as f32 / 100.;
                let delay = delay.parse::<u64>().ok()?.min(60_000) as f32 / 1000.;
                let mut head = hs.grid(r.2, r.3);
                let guard = stick.map(|(m, t, rad)| {
                    let g = Guard::new(m, t, rad, r, kind.bar());
                    if kind.bar() {
                        soften_head_boundary(&mut head, r.2, (24. * scale).min(0.28 * g.length));
                    } else {
                        panel.sticks.push(g);
                    }
                    g
                });
                let head = to_u8(&head);
                let body = to_u8(&bs.grid(r.2, r.3));
                let empty_body = guard.is_some() && body.iter().all(|&v| v == 0);
                let mut active = active_box(&head, &body, r.2, r.3);
                if let (Some(bar), true) = (guard, kind.bar()) {
                    // A held bar moves the head by up to its travel, and the bar's own capsule.
                    let reach = (0.4 * bar.length + 8.).ceil() as usize;
                    let (ax, ay, aw, ah) = active;
                    let (mut x0, mut y0) = (ax.saturating_sub(reach), ay.saturating_sub(reach));
                    let (mut x1, mut y1) = ((ax + aw + reach).min(r.2), (ay + ah + reach).min(r.3));
                    if aw == 0 {
                        (x0, y0, x1, y1) = (r.2, r.3, 0, 0);
                    }
                    let pad = bar.radius + (bar.radius * 0.25).clamp(4., 24.) + 2.;
                    let (l, t, rr, bt) = bar.bounds;
                    let local = |v: f32, o: usize, max: usize| ((v - o as f32).max(0.) as usize).min(max);
                    x0 = x0.min(local(l - pad, r.0, r.2));
                    y0 = y0.min(local(t - pad, r.1, r.3));
                    x1 = x1.max(local(rr + pad + 1., r.0, r.2));
                    y1 = y1.max(local(bt + pad + 1., r.1, r.3));
                    active = if x1 > x0 && y1 > y0 { (x0, y0, x1 - x0, y1 - y0) } else { (0, 0, r.2, r.3) };
                }
                panel.duration = panel.duration.max(delay + kind.length().max(also.map_or(0., Kind::length)));
                panel.puppets.push(Puppet {
                    x: r.0,
                    y: r.1,
                    w: r.2,
                    h: r.3,
                    head,
                    body,
                    empty_body,
                    pivot: (pivot.0 as f32, pivot.1 as f32),
                    scale,
                    kind,
                    also,
                    delay,
                    stick: guard,
                    active,
                });
            }
            ["S", kind, x, y, w, h, cols, rows, bits, delay] => {
                let kind = Kind::parse(kind)?;
                if !matches!(kind, Kind::Pop | Kind::Hop | Kind::Shake) {
                    return None;
                }
                let r = rect(x, y, w, h)?;
                let alpha = Shape::parse_bits(cols, rows, bits)?.grid(r.2, r.3);
                let delay = delay.parse::<u64>().ok()?.min(60_000) as f32 / 1000.;
                letters.push((r, alpha, kind, delay));
            }
            // Face boxes and the tears or sweat seen on them: the Windows app's AI motion uses them.
            ["F", ..] => {}
            _ => return None,
        }
    }
    for (r, mut alpha, kind, delay) in letters {
        let mut fixed = Vec::new();
        if !panel.sticks.is_empty() {
            for (i, a) in alpha.iter_mut().enumerate() {
                let (x, y) = (r.0 + i % r.2, r.1 + i / r.2);
                if panel.sticks.iter().any(|s| s.clearance(x as f32, y as f32, 0.) <= 0.) {
                    *a = 0.;
                    fixed.push(i);
                }
            }
        }
        panel.duration = panel.duration.max(delay + kind.length());
        panel.decals.push(Decal { x: r.0, y: r.1, w: r.2, h: r.3, alpha, kind, delay, fixed, base: Mutex::new(None) });
    }
    (!panel.puppets.is_empty() || !panel.decals.is_empty()).then_some(panel)
}

fn build(lines: &Lines, key: u64, width: usize, height: usize, mode: Mode) -> PageMotion {
    let mut panels = Vec::new();
    for (area, line) in &lines.panels {
        match parse_panel(line, (area.x as usize, area.y as usize), width, height) {
            Some(p) => panels.push(p),
            None => log(LOG_DEBUG, &format!("動き: コマ({},{}) の指示を読めないので動かさない", area.x, area.y)),
        }
    }
    PageMotion { key, w: width, h: height, mode, panels, people: lines.people, partial: false, why: None }
}

// ---------------------------------------------------------------- motion curves

fn motion_beat(t: f32, start: f32, peak: f32, end: f32) -> f32 {
    let x = if t < peak { (t - start) / (peak - start) } else { (end - t) / (end - peak) };
    let x = x.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn smooth(s: f32) -> f32 {
    let s = s.clamp(0., 1.);
    s * s * (3. - 2. * s)
}

/// Head angle (radians), body shift x and y (pixels) at `u` in 0..1; window_motion.rs v0.4.0.
fn puppet_motion(kind: Kind, u: f32, k: f32) -> (f32, f32, f32) {
    if u <= 0. || u >= 1. {
        return (0., 0., 0.);
    }
    let env = (PI * u).sin();
    let wave = (TAU * u).sin();
    match kind {
        Kind::Happy => (2.5f32.to_radians() * (2. * TAU * u).sin(), 0., -7. * k * wave * wave),
        Kind::Surprised => {
            let recoil = motion_beat(u, 0., 0.16, 0.53);
            (-2f32.to_radians() * recoil, 2. * k * recoil, -8. * k * recoil)
        }
        Kind::Twitch => {
            let first = motion_beat(u, 0.13, 0.24, 0.39);
            let second = 0.72 * motion_beat(u, 0.45, 0.56, 0.73);
            let side = first - second;
            (0.8f32.to_radians() * side, 3.8 * k * side, -2.4 * k * (first + second))
        }
        Kind::Shy => {
            let tuck = motion_beat(u, 0., 0.58, 1.);
            (1.6f32.to_radians() * tuck, -1.8 * k * tuck, -3. * k * tuck)
        }
        Kind::Laugh => {
            let beats = motion_beat(u, 0.05, 0.17, 0.30) + 0.85 * motion_beat(u, 0.31, 0.43, 0.57) + 0.65 * motion_beat(u, 0.58, 0.70, 0.86);
            (-1.2f32.to_radians() * beats, 0.7 * k * beats, -5. * k * beats)
        }
        // v0.4.0fix1（Windows と同じ）: 細かい震えがフラッシュのように見えたので、遅く控えめに
        Kind::Angry => (1.2f32.to_radians() * (3. * TAU * u).sin() * env, 3. * k * (3.5 * TAU * u).sin() * env, 0.),
        Kind::HipBob => (0., 0., -7. * k * (3. * PI * u).sin().powi(2)),
        Kind::Sad => (4f32.to_radians() * env, 0., 3. * k * env),
        Kind::Nervous => (
            1f32.to_radians() * (3. * TAU * u).sin() * env,
            2. * k * (4. * TAU * u).sin() * env,
            -1.5 * k * (2. * TAU * u).sin().abs(),
        ),
        Kind::Flushed => {
            let breath = 0.5 - 0.5 * (4. * TAU * u).cos();
            (1.5f32.to_radians() * (2. * TAU * u).sin() * env, 0., -4. * k * breath)
        }
        _ => (3.5f32.to_radians() * wave, 1.5 * k * wave, -1.5 * k * wave * wave),
    }
}

/// Seconds into panel `i`'s scene at `t` seconds of play, or None when it does not play now.
/// Second value: false once a "once" page has finished for good.
fn panel_local(opts: &Opts, panels: &[Panel], i: usize, t: f32) -> (Option<f32>, bool) {
    let (gap, rest) = PACES[usize::from(opts.frequency.max(1) - 1).min(PACES.len() - 1)];
    let delay = i as f32 * gap;
    let total = panels.iter().enumerate().map(|(k, p)| k as f32 * gap + p.duration).fold(0., f32::max);
    let local = match opts.frequency {
        0 => {
            if t >= total {
                return (None, false);
            }
            t - delay
        }
        CONTINUOUS => {
            if t < delay {
                return (None, true);
            }
            let period = panels[i].duration + 0.35 + ((i * 173) % 650) as f32 / 1000.;
            (t - delay) % period
        }
        _ => (t % (total + rest)) - delay,
    };
    ((0. ..panels[i].duration).contains(&local).then_some(local), true)
}

// ---------------------------------------------------------------- draw

pub const DRAW_MOVED: i32 = 2;
pub const DRAW_IDLE: i32 = 1;
pub const DRAW_NOBODY: i32 = 0;
pub const DRAW_PENDING: i32 = -1;
pub const DRAW_NONE: i32 = -2;

/// The analysis of the shown page, the options, and the t_ms its motion started at.
fn lookup(page: i32, half: i32, w: usize, h: usize, t_ms: i64) -> Result<(Arc<PageMotion>, Opts, i64), i32> {
    let mut s = st();
    if s.mode == Mode::Off {
        return Err(DRAW_NONE);
    }
    if s.current != page {
        s.current = page;
    }
    let slot = (page, half);
    if let Some((m, _)) = s.results.get(&slot) {
        if m.w == w && m.h == h && m.mode == s.mode {
            let m = m.clone();
            let key = m.key;
            let start = match s.shown.get(&slot) {
                Some(&(k, start)) if k == key && start <= t_ms => start,
                _ => {
                    s.shown.insert(slot, (key, t_ms));
                    t_ms
                }
            };
            // Shown with people only and its expressions/lettering dropped from the queue: ask again.
            if m.partial && !(s.working.is_some_and(|(w_, _)| w_ == slot) || s.queue.iter().any(|j| j.slot == slot)) {
                let full = s.gray.get(&slot).filter(|g| g.w == w && g.h == h).map(|g| page_key(g.key, s.mode, &s.opts));
                if let Some(g) = s.gray.get(&slot).filter(|g| g.w == w && g.h == h && full.is_some_and(|k| !s.retried.contains(&k))) {
                    let job = Job { slot, content: g.key, key: page_key(g.key, s.mode, &s.opts), w, h, luma: g.luma.clone(), gen: s.gen, quick_done: false, memo: Vec::new(), fine_memo: Vec::new(), quick_ms: 0. };
                    s.retried.insert(job.key);
                    push(&mut s, job);
                }
            }
            return Ok((m, s.opts, start));
        }
    }
    let queued = s.working.is_some_and(|(w, _)| w == slot) || s.queue.iter().any(|j| j.slot == slot);
    if queued {
        return Err(DRAW_PENDING);
    }
    if let Some(g) = s.gray.get(&slot) {
        if g.w == w && g.h == h {
            let job = Job { slot, content: g.key, key: page_key(g.key, s.mode, &s.opts), w, h, luma: g.luma.clone(), gen: s.gen, quick_done: false, memo: Vec::new(), fine_memo: Vec::new(), quick_ms: 0. };
            push(&mut s, job);
            return Err(DRAW_PENDING);
        }
    }
    Err(DRAW_NONE)
}

/// What one puppet does this frame.
struct Pose {
    /// Expression pass: angle, body shift, head shift, chin drop.
    expr: Option<(f32, f32, f32, f32, f32, f32)>,
    /// Bar pass: advance along the bar.
    advance: f32,
}

fn pose(p: &Puppet, local: f32, opts: &Opts) -> Pose {
    let limit = opts.size_limit();
    let mut out = Pose { expr: None, advance: 0. };
    let ek = match (p.kind, p.also) {
        (Kind::IceBar | Kind::SlideBar, Some(also)) => Some((also, 0.5)),
        (Kind::IceBar | Kind::SlideBar, None) if p.stick.is_some() => None,
        (kind, _) => Some((kind, 1.)),
    };
    if let Some((kind, weight)) = ek {
        let length = kind.length();
        let l = local - p.delay;
        if (0. ..length).contains(&l) {
            let mut scale = p.scale.min(limit) * weight;
            if kind == Kind::HipBob {
                scale *= opts.extra_size(HIP);
            }
            let phase = l / length;
            let swaying = p.kind == Kind::IceBar && p.stick.is_none();
            let e = if let (Kind::Straw, Some(stick)) = (p.kind, p.stick) {
                let d = 4. * scale * opts.extra_size(HEAD) * motion_beat(phase, 0., 0.55, 1.);
                (0., 0., 0., stick.axis.0 * d, stick.axis.1 * d, 0.)
            } else {
                let (angle, mx, my) = if swaying {
                    let wave = (TAU * phase).sin();
                    let hip = opts.extra_size(HIP);
                    (2.5f32.to_radians() * wave * hip, 3. * scale * hip * wave, -2. * scale * hip * wave * wave)
                } else {
                    puppet_motion(kind, phase, scale)
                };
                if kind == Kind::HipBob {
                    (0., 0., 0., 0., my, 0.)
                } else {
                    let chin = if kind == Kind::Shy { -1.8 * my } else { 0. };
                    (angle * weight, mx, my, 0., 0., chin)
                }
            };
            if e.0.abs() > 1e-5 || e.1.abs() > 0.01 || e.2.abs() > 0.01 || e.3.abs() > 0.01 || e.4.abs() > 0.01 {
                out.expr = Some(e);
            }
        }
    }
    if let (true, Some(bar)) = (p.kind.bar(), p.stick) {
        let phase = (local - p.delay) / p.kind.length();
        if (0. ..1.).contains(&phase) {
            let phase = if p.kind == Kind::IceBar && p.empty_body {
                let cycles = phase * 4.5;
                if cycles >= 4. {
                    return out;
                }
                cycles.fract()
            } else {
                phase
            };
            let mode = opts.extra_size(if p.empty_body { SHAFT } else { HEAD });
            let travel = (24. * mode * p.scale.min(limit)).min(0.28 * mode.min(1.4) * bar.length);
            out.advance = travel * motion_beat(phase, 0., 0.55, 1.);
        }
    }
    out
}

/// A region of the page (upright pixels) with buffers indexed region-locally.
#[derive(Clone, Copy)]
struct Region {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Region {
    /// Rows and columns of `rect` (page pixels) inside the region.
    fn clip(&self, x: usize, y: usize, w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
        let (x0, y0) = (x.max(self.x), y.max(self.y));
        let (x1, y1) = ((x + w).min(self.x + self.w), (y + h).min(self.y + self.h));
        (x1 > x0 && y1 > y0).then_some((x0, y0, x1, y1))
    }
}

/// Calls `f(row, slice)` for rows `y0..y1` of `buf` (row length `stride`), on up to 4 threads
/// (frame_pool.rs) when the area is large.
fn par_rows<T: Send>(buf: &mut [T], stride: usize, y0: usize, y1: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if y1 <= y0 {
        return;
    }
    let rows = y1 - y0;
    let part = &mut buf[y0 * stride..y1 * stride];
    if rows * stride < 150_000 || rows < 64 {
        for (r, row) in part.chunks_mut(stride).enumerate() {
            f(y0 + r, row);
        }
        return;
    }
    let per = rows.div_ceil(crate::frame_pool::MAX_THREADS).max(16);
    let chunks: Vec<Mutex<&mut [T]>> = part.chunks_mut(per * stride).map(Mutex::new).collect();
    crate::frame_pool::run(chunks.len(), &|k| {
        let mut chunk = chunks[k].lock().unwrap_or_else(|e| e.into_inner());
        for (r, row) in chunk.chunks_mut(stride).enumerate() {
            f(y0 + k * per + r, row);
        }
    });
}

fn par_rows2(a: &mut [f32], b: &mut [f32], stride: usize, y0: usize, y1: usize, f: impl Fn(usize, &mut [f32], &mut [f32]) + Sync) {
    if y1 <= y0 {
        return;
    }
    let rows = y1 - y0;
    let (pa, pb) = (&mut a[y0 * stride..y1 * stride], &mut b[y0 * stride..y1 * stride]);
    if rows * stride < 150_000 || rows < 64 {
        for (r, (ra, rb)) in pa.chunks_mut(stride).zip(pb.chunks_mut(stride)).enumerate() {
            f(y0 + r, ra, rb);
        }
        return;
    }
    let per = rows.div_ceil(crate::frame_pool::MAX_THREADS).max(16);
    let chunks: Vec<Mutex<(&mut [f32], &mut [f32])>> = pa.chunks_mut(per * stride).zip(pb.chunks_mut(per * stride)).map(Mutex::new).collect();
    crate::frame_pool::run(chunks.len(), &|k| {
        let mut guard = chunks[k].lock().unwrap_or_else(|e| e.into_inner());
        let (ca, cb) = &mut *guard;
        for (r, (ra, rb)) in ca.chunks_mut(stride).zip(cb.chunks_mut(stride)).enumerate() {
            f(y0 + k * per + r, ra, rb);
        }
    });
}

/// Expression pass of one puppet into dx/dy (region-local).
fn add_expression(p: &Puppet, e: (f32, f32, f32, f32, f32, f32), reg: Region, dx: &mut [f32], dy: &mut [f32]) {
    let (angle, mx, my, head_x, head_y, chin) = e;
    let (ax, ay, aw, ah) = p.active;
    let Some((x0, y0, x1, y1)) = reg.clip(p.x + ax, p.y + ay, aw, ah) else { return };
    let (sin, cos) = angle.sin_cos();
    par_rows2(dx, dy, reg.w, y0 - reg.y, y1 - reg.y, |row, dxr, dyr| {
        let ry = row + reg.y - p.y;
        let oy = ry as f32 - p.pivot.1;
        for gx in x0..x1 {
            let rx = gx - p.x;
            let i = ry * p.w + rx;
            let (hw, bw) = (p.head[i], p.body[i]);
            if hw == 0 && bw == 0 {
                continue;
            }
            let (hw, bw) = (hw as f32 / 255., bw as f32 / 255.);
            let ox = rx as f32 - p.pivot.0;
            let l = gx - reg.x;
            dxr[l] += hw * ((cos - 1.) * ox - sin * oy + head_x) + bw * mx;
            dyr[l] += hw * (sin * ox + (cos - 1.) * oy + chin + head_y) + bw * my;
        }
    });
}

/// Bar pass (window_motion.rs draw_ice_bar): the head travels along a held bar whose visible
/// part compresses toward the handle, or a lower body thrusts along its shaft.
fn add_bar(p: &Puppet, bar: Guard, advance: f32, reg: Region, dx: &mut [f32], dy: &mut [f32]) {
    if advance <= 0. {
        return;
    }
    let (ax, ay) = bar.axis;
    let shift_x = (advance * ax).round() as isize;
    let shift_y = (advance * ay).round() as isize;
    let feather = (bar.radius * 0.25).clamp(4., 24.);
    let (ox, oy, ow, oh) = p.active;
    let Some((x0, y0, x1, y1)) = reg.clip(p.x + ox, p.y + oy, ow, oh) else { return };
    let (pw, ph) = (p.w, p.h);
    par_rows2(dx, dy, reg.w, y0 - reg.y, y1 - reg.y, |row, dxr, dyr| {
        let gy = row + reg.y;
        let ry = gy - p.y;
        let sy = ry as isize - shift_y;
        let v = gy as f32 - bar.mouth.1;
        for gx in x0..x1 {
            let rx = gx - p.x;
            let sx = rx as isize - shift_x;
            let mut head = p.head[ry * pw + rx] as f32 / 255.;
            if (0..pw as isize).contains(&sx) && (0..ph as isize).contains(&sy) {
                head = head.max(p.head[sy as usize * pw + sx as usize] as f32 / 255.);
            }
            let u = gx as f32 - bar.mouth.0;
            let along = u * ax + v * ay;
            let across = (u * ay - v * ax).abs();
            let mut travel = advance * head;
            let l = gx - reg.x;
            if across < bar.radius + feather && along > -bar.radius && along < bar.length + 2. * bar.radius {
                let cover = smooth((bar.radius + feather - across) / feather)
                    * smooth(1. + along / bar.radius)
                    * smooth((bar.length + 2. * bar.radius - along) / bar.radius);
                let target = if p.empty_body { advance } else { advance * ((bar.length - along) / (bar.length - advance)).clamp(0., 1.) };
                travel += cover * (target - travel);
                dxr[l] *= 1. - cover;
                dyr[l] *= 1. - cover;
            }
            let edge = rx.min(pw - 1 - rx).min(ry.min(ph - 1 - ry));
            travel *= smooth(edge as f32 / 8.);
            dxr[l] += ax * travel;
            dyr[l] += ay * travel;
        }
    });
}

/// Writes the displaced pixels of one puppet's moving part from `clean` into `out`.
fn warp_out(p: &Puppet, sticks: &[Guard], reg: Region, clean: &[u8], dx: &[f32], dy: &[f32], out: &mut [u8]) {
    let (ax, ay, aw, ah) = p.active;
    let Some((x0, y0, x1, y1)) = reg.clip(p.x + ax, p.y + ay, aw, ah) else { return };
    let (w, h) = ((reg.w - 1) as f32, (reg.h - 1) as f32);
    par_rows(out, reg.w * 4, y0 - reg.y, y1 - reg.y, |row, line| {
        let gy = row + reg.y;
        for gx in x0..x1 {
            let l = gx - reg.x;
            let g = row * reg.w + l;
            let (mut ddx, mut ddy) = (dx[g], dy[g]);
            if ddx.abs() < 0.01 && ddy.abs() < 0.01 {
                continue;
            }
            for s in sticks {
                s.limit(gx as f32, gy as f32, &mut ddx, &mut ddy);
            }
            if ddx.abs() < 0.01 && ddy.abs() < 0.01 {
                continue;
            }
            let sx = (l as f32 - ddx).clamp(0., w);
            let sy = (row as f32 - ddy).clamp(0., h);
            let (sx0, sy0) = (sx as usize, sy as usize);
            let (sx1, sy1) = ((sx0 + 1).min(reg.w - 1), (sy0 + 1).min(reg.h - 1));
            let (fx, fy) = (sx - sx0 as f32, sy - sy0 as f32);
            let o = l * 4;
            for c in 0..3 {
                let at = |xx: usize, yy: usize| clean[4 * (yy * reg.w + xx) + c] as f32;
                let top = at(sx0, sy0) + fx * (at(sx1, sy0) - at(sx0, sy0));
                let bottom = at(sx0, sy1) + fx * (at(sx1, sy1) - at(sx0, sy1));
                line[o + c] = (top + fy * (bottom - top)).round() as u8;
            }
        }
    });
}

/// The lettering's area with the lettering filled in from around it (onion peeling).
fn inpaint(clean: &[u8], alpha: &[f32], width: usize, height: usize) -> Vec<u8> {
    let mut base = clean.to_vec();
    let mut known: Vec<bool> = alpha.iter().map(|&a| a < 0.05).collect();
    loop {
        let mut filled = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                if known[i] {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 3], 0);
                let near = [(x > 0).then(|| i - 1), (x + 1 < width).then(|| i + 1), (y > 0).then(|| i - width), (y + 1 < height).then(|| i + width)];
                for j in near.into_iter().flatten().filter(|&j| known[j]) {
                    for c in 0..3 {
                        sum[c] += base[4 * j + c] as u32;
                    }
                    n += 1;
                }
                if n > 0 {
                    filled.push((i, sum.map(|v| (v / n) as u8)));
                }
            }
        }
        if filled.is_empty() {
            break;
        }
        for (i, color) in filled {
            base[4 * i..4 * i + 3].copy_from_slice(&color);
            known[i] = true;
        }
    }
    base
}

/// Draws one moving lettering over `out` (window_motion.rs Sticker::draw_over). The decal
/// must lie inside the region.
fn draw_decal(d: &Decal, t: f32, reg: Region, clean: &[u8], out: &mut [u8]) {
    let (lx, ly) = (d.x - reg.x, d.y - reg.y);
    let (width, height) = (d.w, d.h);
    // The area as it is now (gray, then colored): fill the lettering in again when it changed.
    let mut sub = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let s = 4 * ((ly + y) * reg.w + lx);
        sub.extend_from_slice(&clean[s..s + 4 * width]);
    }
    let sum = crate::cache::fnv(0, &sub);
    let mut guard = d.base.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|(k, _, _)| *k != sum) {
        let base = inpaint(&sub, &d.alpha, width, height);
        *guard = Some((sum, sub, base));
    }
    let Some((_, sub, base)) = guard.as_ref() else { return };
    let size = width.min(height) as f32;
    let envelope = (PI * t).sin();
    let (scale, sdx, sdy) = match d.kind {
        Kind::Pop => (1. + 0.16 * envelope * (1. + 0.35 * (TAU * t).sin()), 0., 0.),
        Kind::Hop => (1., 0., -(size * 0.10).clamp(3., 14.) * (TAU * t).sin().abs()),
        Kind::Shake => (1., (size * 0.04).clamp(2., 5.) * (TAU * 2. * t).sin() * envelope, 0.),
        _ => (1., 0., 0.),
    };
    let (cx, cy) = (width as f32 / 2., height as f32 / 2.);
    let (w, h) = ((width - 1) as f32, (height - 1) as f32);
    let bil = |sx: f32, sy: f32, at: &dyn Fn(usize, usize) -> f32| {
        let (x0, y0) = (sx as usize, sy as usize);
        let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
        let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
        let top = at(x0, y0) + fx * (at(x1, y0) - at(x0, y0));
        let bottom = at(x0, y1) + fx * (at(x1, y1) - at(x0, y1));
        top + fy * (bottom - top)
    };
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let sx = (x as f32 + 0.5 - cx - sdx) / scale + cx - 0.5;
            let sy = (y as f32 + 0.5 - cy - sdy) / scale + cy - 0.5;
            let inside = (0. ..=w).contains(&sx) && (0. ..=h).contains(&sy);
            let a = if inside { bil(sx, sy, &|xx, yy| d.alpha[yy * width + xx]) } else { 0. };
            let lift = d.alpha[i] >= 0.05;
            if !lift && a <= 0.001 {
                continue;
            }
            let dst = 4 * ((ly + y) * reg.w + lx + x);
            for c in 0..3 {
                let under = if lift { base[4 * i + c] } else { out[dst + c] };
                out[dst + c] = if a <= 0.001 {
                    under
                } else {
                    let u = under as f32;
                    (u + a * (bil(sx, sy, &|xx, yy| sub[4 * (yy * width + xx) + c] as f32) - u)).round() as u8
                };
            }
        }
    }
    for &i in &d.fixed {
        let dst = 4 * ((ly + i / width) * reg.w + lx + i % width);
        out[dst..dst + 4].copy_from_slice(&sub[4 * i..4 * i + 4]);
    }
}

/// dx, dy, clean and out of the last frame, reused.
type Scratch = (Vec<f32>, Vec<f32>, Vec<u8>, Vec<u8>);

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Warps the page (page, half) that the viewer has just drawn into the screen bitmap `px`
/// (RGBA, `bw` x `bh`, `stride` bytes) with its top left at (`dl`, `dt`); the page is `w` x `h`
/// in the bitmap (its scaled size). `rotated`: the page is drawn turned 90° clockwise
/// (pseland), so `w` x `h` is its upright height x width. `t_ms` counts from when the page appeared.
#[allow(clippy::too_many_arguments)]
pub fn draw(px: &mut [u8], bw: usize, bh: usize, stride: usize, page: i32, half: i32, dl: i32, dt: i32, w: usize, h: usize, rotated: bool, t_ms: i64) -> i32 {
    draw_frame(px, bw, bh, stride, page, half, dl, dt, w, h, rotated, t_ms, false)
}

/// What the last moved frame overwrote, to put back when the viewer did not redraw the page.
struct Restore {
    key: (i32, i32, i32, i32, usize, usize, bool, usize, usize, usize),
    /// Upright rectangle (x0, y0, x1, y1) of the page that was overwritten.
    rect: (usize, usize, usize, usize),
    /// Its clean pixels, upright, row by row.
    px: Vec<u8>,
}

static RESTORE: Mutex<Vec<Restore>> = Mutex::new(Vec::new());

/// Bitmap offset of the upright page pixel (ux, uy).
#[allow(clippy::too_many_arguments)]
fn bitmap_at(ux: usize, uy: usize, dl: i32, dt: i32, up_h: usize, stride: usize, rotated: bool) -> usize {
    let (bx, by) = if rotated {
        ((dl as i64 + (up_h - 1 - uy) as i64) as usize, (dt as i64 + ux as i64) as usize)
    } else {
        ((dl as i64 + ux as i64) as usize, (dt as i64 + uy as i64) as usize)
    };
    by * stride + bx * 4
}

/// Like [`draw`]. `reuse`: the viewer did not draw the page again since the last call, so the
/// bitmap still holds the last frame; put back what that frame changed first. Without `reuse`
/// the page is fresh and what was kept for it is dropped.
#[allow(clippy::too_many_arguments)]
pub fn draw_frame(px: &mut [u8], bw: usize, bh: usize, stride: usize, page: i32, half: i32, dl: i32, dt: i32, w: usize, h: usize, rotated: bool, t_ms: i64, reuse: bool) -> i32 {
    let (up_w, up_h) = if rotated { (h, w) } else { (w, h) };
    let key = (page, half, dl, dt, w, h, rotated, bw, bh, stride);
    {
        let mut kept = RESTORE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = kept.iter().position(|r| (r.key.0, r.key.1) == (page, half)) {
            let r = kept.swap_remove(i);
            if reuse && r.key == key {
                let (x0, y0, x1, y1) = r.rect;
                let rw = x1 - x0;
                for y in y0..y1 {
                    let row = &r.px[(y - y0) * rw * 4..(y - y0 + 1) * rw * 4];
                    if rotated {
                        for x in x0..x1 {
                            let d = bitmap_at(x, y, dl, dt, up_h, stride, true);
                            px[d..d + 4].copy_from_slice(&row[(x - x0) * 4..(x - x0 + 1) * 4]);
                        }
                    } else {
                        let d = bitmap_at(x0, y, dl, dt, up_h, stride, false);
                        px[d..d + rw * 4].copy_from_slice(row);
                    }
                }
            }
        }
        kept.retain(|r| (r.key.7, r.key.8, r.key.9) == (bw, bh, stride));
        kept.truncate(4);
    }
    let (motion, opts, start) = match lookup(page, half, up_w, up_h, t_ms) {
        Ok(v) => v,
        Err(code) => return code,
    };
    if motion.panels.is_empty() {
        return DRAW_NOBODY;
    }
    let t = ((t_ms - start).max(0) as f64 / 1000. * f64::from(opts.speed) / 100.) as f32;
    // What plays now.
    let mut playing: Vec<(usize, f32)> = Vec::new();
    let mut more = false;
    for i in 0..motion.panels.len() {
        let (local, left) = panel_local(&opts, &motion.panels, i, t);
        more |= left;
        if let Some(l) = local {
            playing.push((i, l));
        }
    }
    if !more {
        // Played once; while its second pass (expressions, lettering) runs, keep asking.
        let s = st();
        let slot = (page, half);
        let waiting = s.working.is_some_and(|(w, _)| w == slot) || s.queue.iter().any(|j| j.slot == slot);
        return if waiting { DRAW_PENDING } else { DRAW_NOBODY };
    }
    // (panel, puppet, pose) and (panel, decal, phase).
    let mut poses: Vec<(usize, usize, Pose)> = Vec::new();
    let mut decals: Vec<(usize, usize, f32)> = Vec::new();
    for &(i, local) in &playing {
        let panel = &motion.panels[i];
        for (k, p) in panel.puppets.iter().enumerate() {
            let ps = pose(p, local, &opts);
            if ps.expr.is_some() || ps.advance > 0. {
                poses.push((i, k, ps));
            }
        }
        if opts.sfx || !motion.mode.stage2() {
            for (k, d) in panel.decals.iter().enumerate() {
                let l = local - d.delay;
                if (0. ..d.kind.length()).contains(&l) {
                    decals.push((i, k, l / d.kind.length()));
                }
            }
        }
    }
    if poses.is_empty() && decals.is_empty() {
        return DRAW_IDLE;
    }
    // The page's visible part, upright.
    let (pl, pt) = (dl.max(0) as i64, dt.max(0) as i64);
    let pr = (dl as i64 + w as i64).min(bw as i64);
    let pb = (dt as i64 + h as i64).min(bh as i64);
    if pr <= pl || pb <= pt {
        return DRAW_IDLE;
    }
    let (vx0, vy0, vx1, vy1) = if rotated {
        ((pt - dt as i64), (up_h as i64 - (pr - dl as i64)), (pb - dt as i64), (up_h as i64 - (pl - dl as i64)))
    } else {
        ((pl - dl as i64), (pt - dt as i64), (pr - dl as i64), (pb - dt as i64))
    };
    let vis = Region { x: vx0.max(0) as usize, y: vy0.max(0) as usize, w: (vx1.min(up_w as i64) - vx0.max(0)).max(0) as usize, h: (vy1.min(up_h as i64) - vy0.max(0)).max(0) as usize };
    if vis.w < 2 || vis.h < 2 {
        return DRAW_IDLE;
    }
    // Union of the moving parts, clipped to the visible page.
    let (mut ux0, mut uy0, mut ux1, mut uy1) = (usize::MAX, usize::MAX, 0, 0);
    let mut grow = |r: Option<(usize, usize, usize, usize)>| {
        if let Some((x0, y0, x1, y1)) = r {
            ux0 = ux0.min(x0);
            uy0 = uy0.min(y0);
            ux1 = ux1.max(x1);
            uy1 = uy1.max(y1);
        }
    };
    for (i, k, _) in &poses {
        let p = &motion.panels[*i].puppets[*k];
        let (ax, ay, aw, ah) = p.active;
        grow(vis.clip(p.x + ax, p.y + ay, aw, ah));
    }
    // Lettering only when it is entirely on screen (its motion is about its own centre).
    decals.retain(|(i, k, _)| {
        let d = &motion.panels[*i].decals[*k];
        d.x >= vis.x && d.y >= vis.y && d.x + d.w <= vis.x + vis.w && d.y + d.h <= vis.y + vis.h
    });
    for (i, k, _) in &decals {
        let d = &motion.panels[*i].decals[*k];
        grow(vis.clip(d.x, d.y, d.w, d.h));
    }
    if ux1 <= ux0 || uy1 <= uy0 {
        return DRAW_IDLE;
    }
    // Source region: the union plus a margin (pixels move in from some way off), on screen.
    const MARGIN: usize = 96;
    let rx0 = ux0.saturating_sub(MARGIN).max(vis.x);
    let ry0 = uy0.saturating_sub(MARGIN).max(vis.y);
    let rx1 = (ux1 + MARGIN).min(vis.x + vis.w);
    let ry1 = (uy1 + MARGIN).min(vis.y + vis.h);
    let reg = Region { x: rx0, y: ry0, w: rx1 - rx0, h: ry1 - ry0 };
    let to_bitmap = |ux: usize, uy: usize| -> usize {
        let (bx, by) = if rotated {
            ((dl as i64 + (up_h - 1 - uy) as i64) as usize, (dt as i64 + ux as i64) as usize)
        } else {
            ((dl as i64 + ux as i64) as usize, (dt as i64 + uy as i64) as usize)
        };
        by * stride + bx * 4
    };
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (dx, dy, clean, out) = &mut *guard;
        let n = reg.w * reg.h;
        clean.clear();
        clean.resize(n * 4, 0);
        // Copy the region upright out of the bitmap.
        if rotated {
            for y in 0..reg.h {
                for x in 0..reg.w {
                    let s = to_bitmap(reg.x + x, reg.y + y);
                    let d = (y * reg.w + x) * 4;
                    clean[d..d + 4].copy_from_slice(&px[s..s + 4]);
                }
            }
        } else {
            for y in 0..reg.h {
                let s = to_bitmap(reg.x, reg.y + y);
                clean[y * reg.w * 4..(y + 1) * reg.w * 4].copy_from_slice(&px[s..s + reg.w * 4]);
            }
        }
        out.clear();
        out.extend_from_slice(clean);
        dx.clear();
        dx.resize(n, 0.);
        dy.clear();
        dy.resize(n, 0.);
        for (i, k, ps) in &poses {
            let p = &motion.panels[*i].puppets[*k];
            if let Some(e) = ps.expr {
                add_expression(p, e, reg, dx, dy);
            }
        }
        for (i, k, ps) in &poses {
            let p = &motion.panels[*i].puppets[*k];
            if let (Some(bar), true) = (p.stick, ps.advance > 0.) {
                add_bar(p, bar, ps.advance, reg, dx, dy);
            }
        }
        for (i, k, _) in &poses {
            let panel = &motion.panels[*i];
            warp_out(&panel.puppets[*k], &panel.sticks, reg, clean, dx, dy, out);
        }
        for (i, k, phase) in &decals {
            draw_decal(&motion.panels[*i].decals[*k], *phase, reg, clean, out);
        }
        // Keep the clean union, to put back before the next frame when the page is not redrawn.
        let uw = ux1 - ux0;
        let mut keep = Vec::with_capacity(uw * (uy1 - uy0) * 4);
        for y in uy0..uy1 {
            let s = ((y - reg.y) * reg.w + ux0 - reg.x) * 4;
            keep.extend_from_slice(&clean[s..s + uw * 4]);
        }
        RESTORE.lock().unwrap_or_else(|e| e.into_inner()).push(Restore { key, rect: (ux0, uy0, ux1, uy1), px: keep });
        // Back into the bitmap: only the moving parts' union.
        for y in uy0..uy1 {
            let ly = y - reg.y;
            if rotated {
                for x in ux0..ux1 {
                    let s = (ly * reg.w + x - reg.x) * 4;
                    let d = to_bitmap(x, y);
                    px[d..d + 4].copy_from_slice(&out[s..s + 4]);
                }
            } else {
                let s = (ly * reg.w + ux0 - reg.x) * 4;
                let d = to_bitmap(ux0, y);
                px[d..d + (ux1 - ux0) * 4].copy_from_slice(&out[s..s + (ux1 - ux0) * 4]);
            }
        }
    });
    DRAW_MOVED
}

// ---------------------------------------------------------------- XNNPACK trial

/// A made-up page for the XNNPACK trials: gray gradients, rings and bars, so that the models
/// see edges and shapes like those of a manga page.
pub fn trial_page(w: usize, h: usize) -> Vec<u8> {
    let mut px = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let ring = ((fx - 0.5).hypot(fy - 0.35) * 40.).sin() > 0.6;
            let bar = (y / 40) % 7 == 0 || (x / 60) % 9 == 0;
            px[y * w + x] = if ring || bar { 20 } else { (200. + 40. * (fx * 6.).sin()) as u8 };
        }
    }
    px
}

/// 試しで答えを比べるときのしきい値（ふだんの0.35より低く、比べる数を増やす）
const TRIAL_CHECK_TH: f32 = 0.2;

/// assets/ccm/trial-page.gray: 幅・高さ（u32 LE）のあとにグレーの画素。
fn trial_people_page(dir: &Path) -> Option<ccm_motion_core::frame::Luma> {
    let b = std::fs::read(dir.join("trial-page.gray")).ok()?;
    if b.len() < 8 {
        return None;
    }
    let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    let h = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    if w == 0 || h == 0 || b.len() != 8 + w * h {
        return None;
    }
    Some(ccm_motion_core::frame::Luma { w, h, px: b[8..].to_vec() })
}

fn det_list(d: &ccm_motion_core::Detections) -> Vec<(u8, f32, [f32; 4])> {
    let mut v = Vec::new();
    for (k, list) in [(0u8, &d.bodies), (1, &d.text), (2, &d.frames), (3, &d.faces)] {
        for (s, b) in list.iter() {
            v.push((k, *s, [b[0], b[1], b[2], b[3]]));
        }
    }
    v
}

fn box_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
    if u > 0.0 { ix * iy / u } else { 0.0 }
}

/// CPU の答え want と、アクセラレータの答え got がだいたい同じか。
/// はっきりした検出（0.3以上）の7割以上が同じ種類・IoU 0.5 以上で見つかり、余分な強い検出が少なければ同じとみなす。
fn same_detections(want: &ccm_motion_core::Detections, got: &ccm_motion_core::Detections) -> Result<(), String> {
    let w = det_list(want);
    let g = det_list(got);
    let near = |x: &(u8, f32, [f32; 4]), list: &[(u8, f32, [f32; 4])], min: f32| {
        list.iter().any(|y| y.0 == x.0 && y.1 >= min && box_iou(&x.2, &y.2) >= 0.5)
    };
    let strong: Vec<_> = w.iter().filter(|x| x.1 >= 0.3).collect();
    let found = strong.iter().filter(|x| near(x, &g, 0.0)).count();
    let extra = g.iter().filter(|x| x.1 >= 0.5 && !near(x, &w, 0.0)).count();
    let n = strong.len();
    let ok_found = n == 0 || found * 10 >= n * 7;
    let ok_extra = extra <= (n / 3).max(2);
    if ok_found && ok_extra {
        Ok(())
    } else {
        Err(format!("Model produced different detections (cpu {n}, same {found}, extra {extra})"))
    }
}

/// Runs one motion model ("rt640", "rt1280", "tagger", "letters") once with XNNPACK on a
/// made-up page. Meant for a separate process: if XNNPACK crashes on the model, only that
/// process goes. "ok" when XNNPACK ran it; "cpu: …" when ONNX Runtime would not take it
/// there (the app then runs it on the CPU anyway); "error: …" for any other failure.
fn size_of_rt(which: &str) -> usize {
    if which == "rt1280" { 1280 } else { 640 }
}

/// 人物640の前半を LiteRT の GPU で動かし、いつもの CPU（ONNX Runtime INT8）の答え・速さと比べる。
/// 別プロセス用（GPU のドライバで落ちてもそのプロセスだけ）。"ok"、"error: …"。
pub fn gpu_trial(dir: &Path, which: &str, threads: i32) -> String {
    let threads = threads.clamp(1, 8);
    if which == "tagger" {
        if !crate::litert::available() {
            return "error: LiteRT is not set up".into();
        }
        return match gpu_trial_tagger(dir, threads) {
            Ok(0) => "ok".into(),
            Ok(p) => format!("ok:{p}"),
            Err(e) => format!("error: {e}"),
        };
    }
    let r: Result<(), String> = (|| {
        if !crate::litert::available() {
            return Err("LiteRT is not set up".into());
        }
        if which == "letters" {
            return gpu_trial_letters(dir, threads);
        }
        if which != "rt640" {
            return Err("GPUで試すのは人物640・表情・擬音だけ".into());
        }
        let page = trial_people_page(dir).ok_or("見本ページ（trial-page.gray）がありません")?;
        crate::crash::stage("モデルを読み込んで組み込む");
        let t0 = Instant::now();
        let enc = crate::litert::LiteRtModel::open(&dir.join(RT_640_ENC), true, threads)?;
        let mixed = enc.mixed;
        let mut g = ccm_motion_ort::RtDetrSplit::open(ORT_LIB, &dir.join(RT_640_DEC), Box::new(enc), threads, true)?;
        let load = t0.elapsed();
        g.threshold = TRIAL_CHECK_TH;
        crate::crash::stage("1回動かす");
        // One look each: the same work on both sides. The best of three, because the coloring of the
        // app runs at the same time (Pixel 7 Pro: 680 ms, and 1264 ms at a busy moment).
        let got = g.look(&page)?;
        let mut gpu_ms = u128::MAX;
        for _ in 0..3 {
            let t1 = Instant::now();
            let _ = g.look(&page)?;
            gpu_ms = gpu_ms.min(t1.elapsed().as_millis());
        }
        drop(g);
        crate::crash::stage("CPUと答えを比べる");
        let mut c = ccm_motion_ort::RtDetr::open_on(ORT_LIB, &dir.join(RT_640), 640, threads, true, Device::Cpu)?;
        c.threshold = TRIAL_CHECK_TH;
        let want = c.look(&page)?;
        let mut cpu_ms = u128::MAX;
        for _ in 0..3 {
            let t2 = Instant::now();
            let _ = c.look(&page)?;
            cpu_ms = cpu_ms.min(t2.elapsed().as_millis());
        }
        let how = if mixed { "GPU（一部CPU）" } else { "GPU" };
        log(LOG_INFO, &format!("GPUの試し 人物640: 読み込み {:.1}秒、1枚 {how} {gpu_ms}ms・CPU {cpu_ms}ms", load.as_secs_f32()));
        same_detections(&want, &got)?;
        // GPU is used only when it is clearly faster (the CPU then stays free for the other models).
        if gpu_ms * 10 > cpu_ms * 8 {
            return Err(format!("{how}が速くない（{gpu_ms}ms、CPU {cpu_ms}ms）"));
        }
        Ok(())
    })();
    match r {
        Ok(()) => "ok".into(),
        Err(e) => format!("error: {e}"),
    }
}

/// 表情（wd-convnext）を GPU と CPU（どちらも LiteRT）で同じ顔に動かし、答えと速さを比べる。
fn gpu_trial_tagger(dir: &Path, threads: i32) -> Result<i32, String> {
    let page = trial_people_page(dir).ok_or("見本ページ（trial-page.gray）がありません")?;
    let s = CnxTagger::SIZE;
    // 見本ページの真ん中あたりを正方形に切って、顔の代わりにする
    let side = page.w.min(page.h).min(s * 2);
    let (x0, y0) = ((page.w - side) / 2, (page.h - side) / 3);
    let mut px = Vec::with_capacity(side * side * 3);
    for y in 0..side {
        for x in 0..side {
            let v = page.px[(y0 + y) * page.w + x0 + x];
            px.extend_from_slice(&[v, v, v]);
        }
    }
    let crop = ccm_motion_core::img::Rgb { w: side, h: side, px };
    let mut input = Vec::with_capacity(s * s * 3);
    ccm_motion_core::expression::tagger_input(&crop, s, &mut input);
    crate::crash::stage("CPUで答えを作る");
    let mut c = crate::litert::LiteRtModel::open(&dir.join(TAGGER), false, threads)?;
    let _ = c.run(&input)?;
    let t2 = Instant::now();
    let want = c.run(&input)?;
    let cpu_ms = t2.elapsed().as_millis();
    drop(c);
    // v0.4.1: FP16 first; when its answer is off (Adreno 610: 0.16), FP16 storage with FP32 math,
    // then FP32. A higher precision is only slower, so a slow pass ends the trial.
    let names = ["FP16", "FP16+FP32計算", "FP32"];
    let mut last = String::new();
    for p in 0..3i32 {
        let name = names[p as usize];
        crate::crash::stage(&format!("GPU {name} を読み込んで組み込む"));
        let t0 = Instant::now();
        let mut g = crate::litert::LiteRtModel::open_with(&dir.join(TAGGER), true, threads, p)?;
        if g.mixed {
            return Err(tr!("全部はGPUで開けない", "Cannot run entirely on the GPU", "无法完全在GPU上运行"));
        }
        let load = t0.elapsed();
        crate::crash::stage(&format!("GPU {name} で動かす"));
        let _ = g.run(&input)?;
        let t1 = Instant::now();
        let got = g.run(&input)?;
        let gpu_ms = t1.elapsed().as_millis();
        drop(g);
        if want.len() != got.len() || want.is_empty() {
            return Err(format!("出力の数が違う（GPU {}・CPU {}）", got.len(), want.len()));
        }
        let diff = want.iter().zip(&got).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        log(LOG_INFO, &format!("GPUの試し 表情 {name}: 読み込み {:.1}秒、1顔 GPU {gpu_ms}ms・CPU {cpu_ms}ms、確からしさの差 最大{diff:.3}", load.as_secs_f32()));
        if !diff.is_finite() || diff > 0.05 {
            last = format!("GPUの答えがCPUと違う（different: 差{diff:.3}、{name}）");
            continue;
        }
        if gpu_ms * 10 > cpu_ms * 8 {
            return Err(format!("GPUが速くない（{gpu_ms}ms、CPU {cpu_ms}ms、{name}）"));
        }
        return Ok(p);
    }
    Err(last)
}

/// 擬音（Koharu）の前半を GPU と CPU（どちらも LiteRT、同じファイル）で同じページに動かし、
/// 特徴の差を見る（FP16 のあふれなどで崩れていないか）。速さは、いつもの CPU（ONNX Runtime INT8）と比べる。
fn gpu_trial_letters(dir: &Path, threads: i32) -> Result<(), String> {
    use ccm_motion_core::sfx::LetterDetector;
    let page = trial_people_page(dir).ok_or("見本ページ（trial-page.gray）がありません")?;
    let mut px = Vec::with_capacity(page.w * page.h * 3);
    for &v in &page.px {
        px.extend_from_slice(&[v, v, v]);
    }
    let rgb = ccm_motion_core::img::Rgb { w: page.w, h: page.h, px };
    crate::crash::stage("モデルを読み込んで組み込む");
    let t0 = Instant::now();
    let mut g = open_letters_gpu(dir, threads)?;
    let load = t0.elapsed();
    crate::crash::stage("1回動かす");
    let _ = g.detect(&rgb)?;
    let t1 = Instant::now();
    let got = g.encode(&rgb)?;
    let enc_ms = t1.elapsed().as_millis();
    let t1 = Instant::now();
    let _ = g.decode(&rgb, &got)?;
    let gpu_ms = enc_ms + t1.elapsed().as_millis();
    drop(g);
    crate::crash::stage("CPUと答えを比べる");
    let want = {
        let mut c = crate::litert::LiteRtModel::open(&dir.join(LETTERS_ENC), false, threads)?;
        let input = ccm_motion_core::sfx::koharu_input(&rgb, 768);
        let nhwc = c.run(&input)?;
        ccm_motion_ort::nhwc_to_nchw(&nhwc, 64 * 64, ccm_motion_ort::KOHARU_FEAT)
    };
    if want.len() != got.len() || want.is_empty() {
        return Err(format!("出力の数が違う（GPU {}・CPU {}）", got.len(), want.len()));
    }
    // 特徴の相対誤差（二乗の和の比）
    let (mut e, mut n) = (0f64, 0f64);
    for (x, y) in want.iter().zip(&got) {
        e += ((x - y) as f64).powi(2);
        n += (*x as f64).powi(2);
    }
    let rel = (e / n.max(1e-12)).sqrt();
    let mut c = ccm_motion_ort::Koharu::open_on(ORT_LIB, &dir.join(LETTERS), threads, true, Device::Cpu)?;
    let _ = c.detect(&rgb)?;
    let t2 = Instant::now();
    let _ = c.detect(&rgb)?;
    let cpu_ms = t2.elapsed().as_millis();
    log(LOG_INFO, &format!("GPUの試し 擬音: 読み込み {:.1}秒、1枚 GPU {gpu_ms}ms（前半{enc_ms}ms）・CPU {cpu_ms}ms、特徴の差 {:.4}", load.as_secs_f32(), rel));
    if !rel.is_finite() || rel > 0.05 {
        return Err(format!("GPUの答えがCPUと違う（different: 差{rel:.4}）"));
    }
    if gpu_ms * 10 > cpu_ms * 8 {
        return Err(format!("GPUが速くない（{gpu_ms}ms、CPU {cpu_ms}ms）"));
    }
    Ok(())
}

/// 表情（wd-convnext-tagger-v3）を LiteRT で（GPU か CPU）。1回に1顔（モデルの形が1枚で固定）。
pub struct CnxTagger {
    model: crate::litert::LiteRtModel,
    tags: std::collections::HashMap<String, usize>,
    classes: usize,
}

impl CnxTagger {
    pub const SIZE: usize = 448;

    pub fn open(dir: &Path, gpu: bool, threads: i32) -> Result<Self, String> {
        let path = dir.join(TAGGER);
        if !path.is_file() {
            return Err(tr!("{TAGGER} がありません", "{TAGGER} is missing", "缺少 {TAGGER}"));
        }
        if !crate::litert::available() {
            return Err("LiteRT is not set up".into());
        }
        let csv = dir.join(TAGS);
        let text = std::fs::read_to_string(&csv).map_err(|e| format!("{}: {e}", csv.display()))?;
        let mut tags = std::collections::HashMap::new();
        let mut header: Option<usize> = None;
        let mut classes = 0;
        for line in text.lines() {
            let cols: Vec<&str> = line.split(',').collect();
            match header {
                None => header = Some(cols.iter().position(|c| *c == "name").ok_or("selected_tags.csv: no name column")?),
                Some(n) => {
                    if let Some(name) = cols.get(n) {
                        tags.entry(name.to_string()).or_insert(classes);
                    }
                    classes += 1;
                }
            }
        }
        let precision = if gpu { TAGGER_GPU_PRECISION.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
        let model = crate::litert::LiteRtModel::open_with(&path, gpu, threads, precision)?;
        if gpu && model.mixed {
            return Err(tr!("全部はGPUで開けない", "Cannot run entirely on the GPU", "无法完全在GPU上运行"));
        }
        Ok(Self { model, tags, classes })
    }
}

impl ccm_motion_core::expression::Tagger for CnxTagger {
    fn scores(&mut self, crops: &[ccm_motion_core::img::Rgb], names: &[&str]) -> Result<Vec<ccm_motion_core::expression::Scores>, String> {
        let s = Self::SIZE;
        let wanted: Vec<(&str, usize)> = names.iter().filter_map(|n| self.tags.get(*n).map(|i| (*n, *i))).collect();
        let mut out = Vec::with_capacity(crops.len());
        let mut input = Vec::with_capacity(s * s * 3);
        for c in crops {
            input.clear();
            ccm_motion_core::expression::tagger_input(c, s, &mut input);
            let probs = self.model.run(&input)?;
            if probs.len() < self.classes {
                return Err(tr!("表情の出力が短い（{} < {}）", "The expression model returned too little ({} < {})", "表情模型的输出过短（{} < {}）", probs.len(), self.classes));
            }
            out.push(ccm_motion_core::expression::Scores(wanted.iter().map(|(name, i)| (name.to_string(), probs[*i])).collect()));
        }
        Ok(out)
    }
}

pub fn xnn_trial(dir: &Path, which: &str, threads: i32, nnapi: bool) -> String {
    let threads = threads.clamp(1, 8);
    let device = if nnapi { Device::Nnapi } else { Device::Xnnpack };
    let (w, h) = (1115usize, 1672usize);
    let gray = trial_page(w, h);
    let rgb = |gray: &[u8], w: usize, h: usize| ccm_motion_core::img::Rgb { w, h, px: gray.iter().flat_map(|v| [*v, *v, *v]).collect() };
    let result: Result<Option<String>, String> = (|| match which {
        "rt640" | "rt1280" => {
            let _ = (nnapi, size_of_rt(which));
            Err("人物はGPU（LiteRT）でだけ試す".into())
        }
        "tagger" => {
            let _ = device;
            Err("表情はGPU（LiteRT）でだけ試す".into())
        }
        "letters" => {
            crate::crash::stage("モデルを読み込んで組み込む");
            let mut k = ccm_motion_ort::Koharu::open_on(ORT_LIB, &dir.join(LETTERS), threads, true, device)?;
            if let Some(e) = k.take_fallback() {
                return Ok(Some(e));
            }
            crate::crash::stage("1回動かす");
            use ccm_motion_core::sfx::LetterDetector;
            k.detect(&rgb(&gray, w, h))?;
            Ok(k.take_fallback())
        }
        _ => Err(format!("unknown model {which}")),
    })();
    match result {
        Ok(None) => "ok".into(),
        Ok(Some(e)) => format!("cpu: {e}"),
        Err(e) => format!("error: {e}"),
    }
}

// ---------------------------------------------------------------- status

fn current_page() -> i32 {
    st().current
}

pub fn mode() -> Mode {
    st().mode
}

/// One line for the on-screen status, empty when the motion is off.
/// Pages waiting for (or in) motion analysis; -1 when motion is off.
pub fn pending() -> i32 {
    let s = st();
    if s.mode == Mode::Off {
        return -1;
    }
    (s.queue.len() + usize::from(s.working.is_some())) as i32
}

/// For the gauges on screen: [state (0 off, 1 on, 2 error), pages analysed, pages waiting,
/// the page on screen (0 nothing, 1 waiting, 2 people only so far, 3 done), people on the GPU (0/1)].
pub fn gauge() -> [i32; 5] {
    let s = st();
    if s.mode == Mode::Off {
        return [0; 5];
    }
    let pending = (s.queue.len() + usize::from(s.working.is_some())) as i32;
    let cur = s.current;
    let here = s.results.iter().filter(|(k, _)| k.0 == cur).map(|(_, (m, _))| m.partial).min();
    let page = match here {
        Some(true) => 2,
        Some(false) => 3,
        None if s.working.is_some_and(|((p, _), _)| p == cur) || s.queue.iter().any(|j| j.slot.0 == cur) => 1,
        None => 0,
    };
    let gpu = s.loads.first().is_some_and(|(n, _)| n.contains("GPU"));
    let done = s.results.keys().map(|k| k.0).collect::<std::collections::HashSet<_>>().len() as i32;
    [if s.error.is_some() { 2 } else { 1 }, done, pending, page, i32::from(gpu)]
}

pub fn stats() -> String {
    let s = st();
    if s.mode == Mode::Off {
        return String::new();
    }
    let label = s.mode.shown();
    let pending = s.queue.len() + usize::from(s.working.is_some());
    let busy = if pending > 0 { tr!("・解析待ち{pending}", ", {pending} waiting", "・待解析{pending}") } else { String::new() };
    if let Some(e) = &s.error {
        return tr!("動き（{label}）: {e}{busy}", "Motion ({label}): {e}{busy}", "动作（{label}）: {e}{busy}");
    }
    let st_ = &s.stats;
    let load = if s.loads.is_empty() {
        String::new()
    } else {
        let parts: Vec<String> = s.loads.iter().map(|(n, ms)| tr!("{n}{:.1}秒", "{n} {:.1} s", "{n}{:.1}秒", ms / 1000.)).collect();
        tr!("・読込 {}", ", loaded {}", "・加载 {}", parts.join(" "))
    };
    // The page on screen: what moves there (not the last page analysed, which with the
    // whole book read ahead is usually far from it).
    let cur = s.current;
    let mut here: Vec<((i32, i32), &Arc<PageMotion>)> = s.results.iter().filter(|(k, _)| k.0 == cur).map(|(k, (m, _))| (*k, m)).collect();
    here.sort_by_key(|(k, _)| k.1);
    let shown = if let Some((_, m)) = here.first() {
        let (people, kinds, decals) = m.summary();
        let moving = if kinds.is_empty() { tr!("動きなし", "no motion", "无动作") } else { kinds.join(",") };
        let more = if m.partial { tr!("・表情と擬音はこれから", ", expressions and sound effects to come", "・表情和拟声词稍后处理") } else { String::new() };
        let why = match (&m.why, people) {
            (Some(w), 0) if !w.is_empty() => tr!("（{w}）", " ({w})", "（{w}）"),
            _ => String::new(),
        };
        tr!("表示中p{}: 人{people}{why} {moving} 擬音{decals}{more}", " p{} on screen: people {people}{why}, {moving}, sound effects {decals}{more}", "当前p{}: 人{people}{why} {moving} 拟声词{decals}{more}", cur + 1)
    } else if s.working.is_some_and(|((p, _), _)| p == cur) || s.queue.iter().any(|j| j.slot.0 == cur) {
        tr!("表示中p{}: 解析待ち", " p{} on screen: waiting for analysis", "当前p{}: 等待解析", cur + 1)
    } else {
        tr!("表示中p{}: 結果なし", " p{} on screen: no result", "当前p{}: 无结果", cur + 1)
    };
    if st_.count == 0 && st_.cached == 0 {
        return tr!("動き（{label}）{shown}{load}{busy}", "Motion ({label}){shown}{load}{busy}", "动作（{label}）{shown}{load}{busy}");
    }
    let last = if st_.last_cached {
        tr!("{:.2}秒（保存から）", "{:.2} s (from saved data)", "{:.2}秒（来自保存）", st_.last_ms / 1000.)
    } else {
        tr!("{:.2}秒", "{:.2} s", "{:.2}秒", st_.last_ms / 1000.)
    };
    let avg = if st_.count > 0 { tr!(" 平均{:.2}秒/{}枚", ", average {:.2} s over {} pages", " 平均{:.2}秒/{}页", st_.sum_ms / 1000. / f64::from(st_.count), st_.count) } else { String::new() };
    let parts = if st_.count > 0 && s.mode.stage2() {
        tr!("（人物{:.1} 表情{:.1} 擬音{:.1}秒）", " (people {:.1}, expressions {:.1}, sound effects {:.1} s)", "（人物{:.1} 表情{:.1} 拟声词{:.1}秒）", st_.last_detect / 1000., st_.last_tag / 1000., st_.last_letters / 1000.)
    } else {
        String::new()
    };
    tr!("動き（{label}）{shown}・最後の解析 p{} {last}{avg}{parts}{load}{busy}", "Motion ({label}){shown}, last analysis p{} {last}{avg}{parts}{load}{busy}", "动作（{label}）{shown}・最近解析 p{} {last}{avg}{parts}{load}{busy}", st_.last_page + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountTagger(usize);
    impl ccm_motion_core::expression::Tagger for CountTagger {
        fn scores(&mut self, crops: &[ccm_motion_core::img::Rgb], _: &[&str]) -> Result<Vec<ccm_motion_core::expression::Scores>, String> {
            self.0 += 1;
            Ok(vec![ccm_motion_core::expression::Scores::default(); crops.len()])
        }
    }

    /// v0.4.1: the slow pass of a page that is no longer shown gives way to the shown page's job,
    /// and keeps giving way for the rest of the page once it did.
    #[test]
    fn slow_pass_gives_way_to_the_shown_page() {
        let job = |page: i32| Job { slot: (page, 0), content: 0, key: 0, w: 1, h: 1, luma: Arc::new(vec![0]), gen: 0, quick_done: false, memo: Vec::new(), fine_memo: Vec::new(), quick_ms: 0. };
        let (old_current, old_queue) = {
            let mut s = st();
            (s.current, std::mem::take(&mut s.queue))
        };
        let mut inner = CountTagger(0);
        let yielded = std::cell::Cell::new(false);
        {
            let mut t = YieldTagger { inner: &mut inner, page: 7, yielded: &yielded };
            use ccm_motion_core::expression::Tagger;
            st().current = 7;
            st().queue.push(job(7));
            assert!(t.scores(&[], &[]).is_ok(), "the shown page never gives way");
            st().queue.clear();
            st().queue.push(job(9));
            st().current = 8;
            assert!(t.scores(&[], &[]).is_ok(), "nothing waits for the shown page: go on");
            st().queue.push(job(8));
            assert_eq!(t.scores(&[], &[]).unwrap_err(), YIELDED);
            st().queue.clear();
            assert!(t.scores(&[], &[]).is_err(), "once it gave way, the rest of the page waits too");
        }
        assert_eq!(inner.0, 2);
        assert!(yielded.get());
        let mut s = st();
        s.current = old_current;
        s.queue = old_queue;
    }

    fn lines(area: Area, line: &str) -> Lines {
        Lines { people: 1, panels: vec![(area, line.into())] }
    }

    fn page(w: usize, h: usize) -> Vec<u8> {
        let mut px = vec![0u8; w * h * 4];
        for (i, p) in px.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % w, i / w);
            p.copy_from_slice(&[(x * 4 % 256) as u8, (y * 4 % 256) as u8, ((x * y) % 251) as u8, 255]);
        }
        px
    }

    /// The tests below share the global state: one at a time.
    fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Puts a result in place for (page, 0) and resets the options.
    fn install(slot: i32, motion: PageMotion, opts: Opts) {
        let mut s = st();
        s.mode = motion.mode;
        s.opts = opts;
        s.shown.remove(&(slot, 0));
        s.results.insert((slot, 0), (Arc::new(motion), 1));
    }

    #[test]
    fn rigs_from_a_scene_line_land_in_page_pixels() {
        let m = build(&lines(Area { x: 10, y: 20, w: 100, h: 100 }, "SCENE 5 6 40 40 | P calm 2 3 20 20 2 2 ffff0000 0000ffff 10 10 100 0"), 1, 200, 200, Mode::Lbp);
        assert_eq!(m.panels.len(), 1);
        let r = &m.panels[0].puppets[0];
        assert_eq!((r.x, r.y, r.w, r.h), (17, 29, 20, 20));
        assert!(r.head[5 * 20 + 5] > 200 && r.body[15 * 20 + 15] > 200 && r.head[15 * 20 + 15] < 10);
        assert!((m.panels[0].duration - 2.8).abs() < 1e-4);
        let (a, x, y) = puppet_motion(Kind::Calm, 0.25, 1.);
        assert!(a > 0. && x > 1. && y < 0.);
    }

    #[test]
    fn a_bad_part_drops_the_whole_panel_as_on_windows() {
        // A straw needs its shaft; an expression after "+" needs a bar.
        for bad in [
            "SCENE 0 0 40 40 | P calm 2 3 20 20 1 1 ff ff 10 10 100 0 | P straw 2 3 20 20 1 1 ff ff 10 10 100 0",
            "SCENE 0 0 40 40 | P calm+happy 2 3 20 20 1 1 ff ff 10 10 100 0",
            "SCENE 0 0 40 40 | P calm 30 30 20 20 1 1 ff ff 10 10 100 0",
        ] {
            assert!(build(&lines(Area { x: 0, y: 0, w: 40, h: 40 }, bad), 1, 100, 100, Mode::Rt640).panels.is_empty(), "{bad}");
        }
        // A face box ("F", written since the Windows app v0.5) is passed over.
        for ok in [
            "SCENE 0 0 40 40 | P ice_bar 2 3 20 20 1 1 ff ff 10 10 100 0",
            "SCENE 0 0 40 40 | P calm 2 3 20 20 1 1 ff ff 10 10 100 0 | F 4 5 10 10 | F 4 5 10 10 tears+sweat",
        ] {
            let m = build(&lines(Area { x: 0, y: 0, w: 40, h: 40 }, ok), 1, 100, 100, Mode::Rt640);
            assert_eq!((m.panels.len(), m.panels[0].puppets.len()), (1, 1), "{ok}");
        }
    }

    #[test]
    fn options_round_trip_and_keep_defaults_for_bad_values() {
        let d = Opts::default();
        assert_eq!((d.face, d.face_in_body, d.body, d.head_up, d.auto_score), (30, 30, 40, 30, 45));
        assert_eq!(Opts::parse(&d.encode()), d);
        let o = Opts::parse("x=0;sfx=0;h=02;sh=10;hp=a2;fs=55;f=0;sp=999;zz=1");
        assert!(!o.expressions && !o.sfx);
        assert_eq!(o.extras, [Extra::Off, Extra::On, Extra::Auto]);
        assert_eq!(o.extra_sizes, [2, 0, 2]);
        assert_eq!((o.face, o.frequency, o.speed), (55, 0, 100));
        assert_eq!(Opts::parse(&o.encode()), o);
        // Only analysis options change the analysis key.
        let mut drawn = d;
        drawn.frequency = 5;
        drawn.extra_sizes = [0, 0, 0];
        assert_eq!(drawn.analysis_tag(Mode::Rt640), d.analysis_tag(Mode::Rt640));
        assert_ne!(o.analysis_tag(Mode::Rt640), d.analysis_tag(Mode::Rt640));
        assert_eq!(o.analysis_tag(Mode::Lbp), "");
        let t = o.tuning(Mode::Rt640);
        assert!(!t.head_aggressive && t.shaft && !t.shaft_auto && t.hip && t.hip_auto);
        assert!((t.face_score - 0.55).abs() < 1e-6 && (t.auto_score - 0.45).abs() < 1e-6);
    }

    #[test]
    fn draw_moves_only_inside_the_rig() {
        let _serial = serial();
        let (w, h) = (64usize, 64usize);
        let mut px = page(w, h);
        let m = build(&lines(Area { x: 0, y: 0, w: 64, h: 64 }, "SCENE 0 0 64 64 | P calm 16 16 32 32 1 1 ff ff 16 16 300 0"), 7, w, h, Mode::Lbp);
        install(3, m, Opts::default());
        let before = px.clone();
        assert_eq!(draw(&mut px, w, h, w * 4, 3, 0, 0, 0, w, h, false, 0), DRAW_IDLE);
        assert_eq!(draw(&mut px, w, h, w * 4, 3, 0, 0, 0, w, h, false, 700), DRAW_MOVED);
        let changed: Vec<usize> = (0..w * h).filter(|&i| px[i * 4..i * 4 + 3] != before[i * 4..i * 4 + 3]).collect();
        assert!(!changed.is_empty());
        assert!(changed.iter().all(|&i| (16..48).contains(&(i % w)) && (16..48).contains(&(i / w))));
        st().mode = Mode::Off;
    }

    #[test]
    fn reuse_puts_back_the_last_frame_before_drawing() {
        let _serial = serial();
        let (w, h) = (64usize, 64usize);
        for rotated in [false, true] {
            let m = build(&lines(Area { x: 0, y: 0, w: 64, h: 64 }, "SCENE 0 0 64 64 | P calm 16 16 32 32 1 1 ff ff 16 16 300 0"), 7, w, h, Mode::Lbp);
            install(13, m, Opts::default());
            let clean = page(w, h);
            // Fresh page each time vs. the same bitmap carried over frame to frame.
            let mut kept = clean.clone();
            for (k, t) in [0i64, 400, 700, 950, 1300, 2000].iter().enumerate() {
                let mut fresh = clean.clone();
                let a = draw_frame(&mut fresh, w, h, w * 4, 13, 0, 0, 0, w, h, rotated, *t, false);
                let b = draw_frame(&mut kept, w, h, w * 4, 13, 0, 0, 0, w, h, rotated, *t, k > 0);
                assert_eq!(a, b);
                assert!(fresh == kept, "frame {k} (t={t}, rotated={rotated}) differs");
            }
            // Without reuse what was kept is dropped: a fresh page stays as drawn.
            let mut again = clean.clone();
            draw_frame(&mut again, w, h, w * 4, 13, 0, 0, 0, w, h, rotated, 700, false);
            assert!(again != clean);
        }
        st().mode = Mode::Off;
    }

    #[test]
    fn once_plays_then_stops_and_speed_scales_time() {
        let _serial = serial();
        let (w, h) = (64usize, 64usize);
        let line = "SCENE 0 0 64 64 | P calm 16 16 32 32 1 1 ff ff 16 16 300 0";
        let mut o = Opts { frequency: 0, ..Opts::default() };
        install(4, build(&lines(Area { x: 0, y: 0, w: 64, h: 64 }, line), 8, w, h, Mode::Lbp), o);
        let mut px = page(w, h);
        assert_eq!(draw(&mut px, w, h, w * 4, 4, 0, 0, 0, w, h, false, 1000), DRAW_IDLE); // starts here
        assert_eq!(draw(&mut px, w, h, w * 4, 4, 0, 0, 0, w, h, false, 1700), DRAW_MOVED);
        assert_eq!(draw(&mut px, w, h, w * 4, 4, 0, 0, 0, w, h, false, 1000 + 2900), DRAW_NOBODY);
        // Twice as fast: over after half the time.
        o.speed = 200;
        install(4, build(&lines(Area { x: 0, y: 0, w: 64, h: 64 }, line), 8, w, h, Mode::Lbp), o);
        assert_eq!(draw(&mut px, w, h, w * 4, 4, 0, 0, 0, w, h, false, 0), DRAW_IDLE);
        assert_eq!(draw(&mut px, w, h, w * 4, 4, 0, 0, 0, w, h, false, 1450), DRAW_NOBODY);
        st().mode = Mode::Off;
    }

    #[test]
    fn hip_bob_moves_straight_up_and_down() {
        let _serial = serial();
        let (_, x, y) = puppet_motion(Kind::HipBob, 1. / 6., 1.);
        assert_eq!(x, 0.);
        assert!(y < -6.);
        let (w, h) = (64usize, 64usize);
        let m = build(&lines(Area { x: 0, y: 0, w: 64, h: 64 }, "SCENE 0 0 64 64 | P hip_bob 16 16 32 32 1 1 ff 00 16 16 100 0"), 9, w, h, Mode::Rt640);
        install(6, m, Opts::default());
        let mut px = page(w, h);
        let before = px.clone();
        draw(&mut px, w, h, w * 4, 6, 0, 0, 0, w, h, false, 0);
        // Hips at the top of a bob: pixels shift up, so each moved pixel came from below in its column.
        assert_eq!(draw(&mut px, w, h, w * 4, 6, 0, 0, 0, w, h, false, 333), DRAW_MOVED);
        let mut moved = 0;
        for y in 20..44 {
            for x in 20..44 {
                let i = (y * w + x) * 4;
                if px[i..i + 3] != before[i..i + 3] {
                    moved += 1;
                    // Red channel encodes x: unchanged when the motion is vertical.
                    assert_eq!(px[i], before[i], "x moved at {x},{y}");
                }
            }
        }
        assert!(moved > 100);
        st().mode = Mode::Off;
    }

    #[test]
    fn ice_bar_with_a_shaft_slides_along_it_and_a_decal_pops() {
        let _serial = serial();
        let (w, h) = (96usize, 96usize);
        // Lower body (empty body weights) with a vertical shaft; lettering at the top left.
        let line = "SCENE 0 0 96 96 | P ice_bar 20 20 50 60 1 1 ff 00 25 30 100 0 25 10 25 55 4 | S pop 2 2 16 12 4 4 ffff 0";
        let m = build(&lines(Area { x: 0, y: 0, w: 96, h: 96 }, line), 10, w, h, Mode::Rt640);
        assert_eq!(m.panels.len(), 1);
        let p = &m.panels[0].puppets[0];
        assert!(p.empty_body && p.stick.is_some());
        assert_eq!(m.panels[0].decals.len(), 1);
        install(7, m, Opts::default());
        let mut px = page(w, h);
        let before = px.clone();
        draw(&mut px, w, h, w * 4, 7, 0, 0, 0, w, h, false, 0);
        assert_eq!(draw(&mut px, w, h, w * 4, 7, 0, 0, 0, w, h, false, 120), DRAW_MOVED);
        let changed = |x0: usize, y0: usize, x1: usize, y1: usize| {
            (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).filter(|&(x, y)| px[(y * w + x) * 4..(y * w + x) * 4 + 3] != before[(y * w + x) * 4..(y * w + x) * 4 + 3]).count()
        };
        assert!(changed(20, 20, 70, 80) > 50, "bar");
        assert!(changed(2, 2, 18, 14) > 10, "decal");
        st().mode = Mode::Off;
    }

    #[test]
    fn a_turned_page_moves_like_the_upright_one_turned() {
        let _serial = serial();
        let (w, h) = (40usize, 60usize);
        let up = page(w, h);
        let turn = |src: &[u8]| {
            let mut t = vec![0u8; w * h * 4];
            for by in 0..w {
                for bx in 0..h {
                    let (ux, uy) = (by, h - 1 - bx);
                    t[(by * h + bx) * 4..(by * h + bx) * 4 + 4].copy_from_slice(&src[(uy * w + ux) * 4..(uy * w + ux) * 4 + 4]);
                }
            }
            t
        };
        let line = "SCENE 0 0 40 60 | P calm 8 10 24 40 1 2 ffff 00ff 12 14 300 0";
        install(5, build(&lines(Area { x: 0, y: 0, w: 40, h: 60 }, line), 9, w, h, Mode::Lbp), Opts::default());
        let mut a = up.clone();
        draw(&mut a, w, h, w * 4, 5, 0, 0, 0, w, h, false, 0);
        assert_eq!(draw(&mut a, w, h, w * 4, 5, 0, 0, 0, w, h, false, 700), DRAW_MOVED);
        let mut b = turn(&up);
        assert_eq!(draw(&mut b, h, w, h * 4, 5, 0, 0, 0, h, w, true, 700), DRAW_MOVED);
        let a_turned = turn(&a);
        let worst = a_turned.iter().zip(&b).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap();
        assert!(worst <= 2, "worst {worst}");
        assert_ne!(a, up);
        st().mode = Mode::Off;
    }
}

// ---------------------------------------------------------------- GPU診断 (one model, one method)

/// 「GPU診断」の1項目（試しのプロセスで1つずつ）: 読み込みと2回の実行の時間、使えたかどうか。
/// `which`: "rt640" "rt1280" "tagger" "letters"（ONNX Runtime）、"tfl:<ファイル名>"（LiteRT）。
/// `method`: "cpu" "xnnpack" "nnapi"（ONNX Runtime）、"gpu" "cpu"（LiteRT）。
pub fn diag(dir: &Path, which: &str, method: &str, threads: i32) -> String {
    let threads = threads.clamp(1, 8);
    let device = match method {
        "xnnpack" => Device::Xnnpack,
        "nnapi" => Device::Nnapi,
        _ => Device::Cpu,
    };
    let (w, h) = (1115usize, 1672usize);
    let gray = trial_page(w, h);
    let rgb = |gray: &[u8], w: usize, h: usize| ccm_motion_core::img::Rgb { w, h, px: gray.iter().flat_map(|v| [*v, *v, *v]).collect() };
    let t0 = Instant::now();
    let mut times: Vec<u128> = Vec::new();
    let mut note = String::new();
    let mut fell_back: Option<String> = None;
    let r: Result<(), String> = (|| {
        if let Some(file) = which.strip_prefix("tfl:") {
            if !crate::litert::available() {
                return Err("LiteRT is not set up".into());
            }
            let path = dir.join(file);
            if !path.is_file() {
                return Err(tr!("{file} がありません", "{file} is missing", "缺少 {file}"));
            }
            let n = if file.starts_with("op-") {
                64 * 64 * 8
            } else if file == TAGGER {
                CnxTagger::SIZE * CnxTagger::SIZE * 3
            } else {
                640 * 640 * 3
            };
            let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 255) as f32 / 255.).collect();
            crate::crash::stage("モデルを読み込んで組み込む");
            let gpu = method == "gpu";
            let mut m = crate::litert::LiteRtModel::open(&path, gpu, threads)?;
            if m.mixed {
                let why = crate::litert::last_gpu_error();
                note += &format!("一部CPU（全部GPUは不可: {}） ", why.chars().take(600).collect::<String>());
            }
            times.push(t0.elapsed().as_millis());
            crate::crash::stage("動かす");
            let mut out = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                out = m.run(&input)?;
                times.push(t.elapsed().as_millis());
            }
            drop(m);
            if gpu {
                crate::crash::stage("CPUと答えを比べる");
                let mut c = crate::litert::LiteRtModel::open(&path, false, threads)?;
                let want = c.run(&input)?;
                let scale = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
                let diff = want.iter().zip(&out).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                note += &format!("CPUとの差{:.3}% ", diff / scale * 100.);
            }
            return Ok(());
        }
        match which {
            "rt640" | "rt1280" => {
                let (file, size) = if which == "rt640" { (RT_640, 640) } else { (RT_1280, 1280) };
                let page = trial_people_page(dir).ok_or("見本ページ（trial-page.gray）がありません")?;
                crate::crash::stage("モデルを読み込んで組み込む");
                let mut d = ccm_motion_ort::RtDetr::open_on(ORT_LIB, &dir.join(file), size, threads, true, device)?;
                fell_back = d.take_fallback();
                d.threshold = TRIAL_CHECK_TH;
                times.push(t0.elapsed().as_millis());
                crate::crash::stage("動かす");
                let mut found = (0, 0);
                for _ in 0..3 {
                    let t = Instant::now();
                    let got = d.look(&page)?;
                    found = (got.bodies.len(), got.faces.len());
                    times.push(t.elapsed().as_millis());
                }
                note += &format!("体{}・顔{} ", found.0, found.1);
            }
            "tagger" => {
                crate::crash::stage("モデルを読み込んで組み込む");
                let mut t = CnxTagger::open(dir, method == "gpu", threads)?;
                times.push(t0.elapsed().as_millis());
                crate::crash::stage("動かす");
                let s = CnxTagger::SIZE;
                use ccm_motion_core::expression::Tagger;
                for _ in 0..3 {
                    let t1 = Instant::now();
                    t.scores(&[rgb(&gray[..s * s], s, s)], &["smile"])?;
                    times.push(t1.elapsed().as_millis());
                }
            }
            "letters" => {
                crate::crash::stage("モデルを読み込んで組み込む");
                let mut k = ccm_motion_ort::Koharu::open_on(ORT_LIB, &dir.join(LETTERS), threads, true, device)?;
                fell_back = k.take_fallback();
                times.push(t0.elapsed().as_millis());
                crate::crash::stage("動かす");
                use ccm_motion_core::sfx::LetterDetector;
                let page = rgb(&gray, w, h);
                for _ in 0..3 {
                    let t1 = Instant::now();
                    k.detect(&page)?;
                    times.push(t1.elapsed().as_millis());
                }
            }
            _ => return Err(format!("unknown model {which}")),
        }
        Ok(())
    })();
    diag_line(r, &times, &note, fell_back)
}

/// "ok 読込 1234ms 1回目 567ms 2回目 456ms 3回目 450ms …" / "fallback …" / "error: …"
pub fn diag_line(r: Result<(), String>, times: &[u128], note: &str, fell_back: Option<String>) -> String {
    let mut s = match (&r, &fell_back) {
        (Err(e), _) => return format!("error: {e}{}", if times.is_empty() { String::new() } else { format!("（読込 {}ms）", times[0]) }),
        (Ok(()), Some(_)) => "cpu".to_string(),
        (Ok(()), None) => "ok".to_string(),
    };
    for (i, t) in times.iter().enumerate() {
        s += &if i == 0 { format!(" 読込{t}ms") } else { format!(" {i}回目{t}ms") };
    }
    if !note.is_empty() {
        s += " ";
        s += note.trim_end();
    }
    if let Some(e) = fell_back {
        s += &format!("（この方式に載らずCPU: {}）", e.chars().take(160).collect::<String>());
    }
    s
}
