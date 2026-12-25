//! ccm-core: the ComiColorMate colorizing core for the Android viewer (ComittoNxX fork).
//!
//! Ways in:
//! - C ABI `ccm_colorize_rgba2`, called from ComittoNxX's image cache thread
//!   (ImageColorize.cpp `ImageColorizeCached`) on a page that is already scaled for the screen
//!   and shown in gray. Only that one thread colorizes, one page at a time, and a page turn
//!   stops the run in progress through the cancel flag and `ccm_cancel`.
//! - JNI `CallCcmLibrary` for settings, model loading (on a background thread), status, the
//!   cover reference, and the on-screen log.
//!
//! Locking: `STATE` holds the engine and is held for a whole inference. Nothing on the UI
//! thread touches it: the UI reads `INFO`, a small record that is only locked briefly.
//! The colorizer takes `STATE` with try_lock and gives up (RESULT_BUSY) rather than wait.
#[macro_use]
mod lang;
mod cache;
mod colorunet;
pub mod crash;
mod frame_pool;
pub mod gif_record;
pub mod litert;
pub mod motion;
mod ort;
pub mod scene;
pub mod v6conv;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::Instant;

pub use colorunet::{Engine, Kind, Reference, Sizes};
pub use ort::{Cancel, RunConfig};
use cache::Cache;
use colorunet::Timing;

/// Model file names looked up in the model folder, first match wins.
/// "-sm" is the INT8 model with its channel Softmax written out as Exp / ReduceSum / Div: ONNX
/// Runtime's Softmax over a non-last axis took a quarter of the whole run (x86: 1.31 s -> 0.80 s,
/// same output to 1e-6).
pub const MODEL_FILES: [&str; 3] = ["colorunet-int8-sm.onnx", "colorunet-int8.onnx", "colorizer-ref-fp16.onnx"];
/// Cover encoder. The "f16w" file keeps FP16 weights but computes in FP32: the plain FP16
/// encoder takes about 30 s on a CPU without FP16 arithmetic, the f16w one about 0.05 s (x86).
pub const ENCODER_FILES: [&str; 2] = ["ref-encoder-f16w.onnx", "ref-encoder-fp32.onnx"];
pub const NULL_TOKENS: &str = "null-tokens.bin";
/// Start of the load error when no colorizer file is there yet (models are downloaded after
/// install): pages stay gray instead of getting the dummy tint.
pub const MISSING: &str = "モデルがありません";
pub const ORT_LIB: &str = "libonnxruntime.so";

pub const RESULT_MODEL: i32 = 0;
pub const RESULT_DUMMY: i32 = 1;
/// The page was left as it is: already in color, or blank.
pub const RESULT_SKIPPED: i32 = 2;
/// Another call holds the engine (model loading, cover learning). Try again later.
pub const RESULT_BUSY: i32 = 3;
/// The model is not loaded yet (still extracting or loading). Try again later.
pub const RESULT_NOT_READY: i32 = 4;
pub const RESULT_ERROR: i32 = -1;
/// Stopped by the cancel flag (page turn). The page is left as it was.
pub const RESULT_CANCELED: i32 = -2;

enum Slot {
    /// Model folder not set, or loading not tried yet.
    Unloaded,
    Ready(Engine),
    /// Loading failed; keep the message and use the dummy tint until the folder changes.
    Failed(String),
}

#[derive(Default, Clone, Copy)]
struct Stats {
    last_ms: u64,
    sum_ms: u64,
    count: u32,
    last_w: usize,
    last_h: usize,
    skipped: u32,
    canceled: u32,
    /// Pages colored from the disk cache, and their total time.
    cached: u32,
    cached_ms: u64,
    last_cached: bool,
    last: Timing,
}

struct State {
    model_dir: Option<PathBuf>,
    /// A colorizer the user placed (used instead of the bundled one when set).
    user_model: Option<PathBuf>,
    config: RunConfig,
    slot: Slot,
    cache: Option<Cache>,
    sizes: Sizes,
    /// File that keeps the current book's cover features (set by the viewer per book).
    book_ref: Option<PathBuf>,
    reference: Option<Reference>,
}

static STATE: Mutex<State> = Mutex::new(State {
    model_dir: None,
    user_model: None,
    config: RunConfig { threads: 4, xnnpack: false, nnapi: false, spin: false, gpu: false },
    slot: Slot::Unloaded,
    cache: None,
    sizes: Sizes { guided: 1152, small: 768 },
    book_ref: None,
    reference: None,
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum Load {
    NoFolder,
    NotLoaded,
    Loading,
    Ready { encoder: bool },
    Failed,
}

/// What the UI reads. Locked only for a moment, never during inference.
struct Info {
    load: Load,
    load_error: Option<String>,
    sizes: Sizes,
    has_reference: bool,
    /// The reference in use is from a page the reader chose (`pick_reference`).
    picked: bool,
    /// Set when a reference is learned for the current book.
    ref_changed: bool,
    stats: Stats,
    /// Page being colorized right now (w, h), for the overlay.
    busy: Option<(usize, usize)>,
    config: RunConfig,
    /// What happened to XNNPACK at the last load (None when not asked).
    xnnpack: Option<Result<(), String>>,
    cache_used: u64,
    last_error: Option<String>,
    log: VecDeque<String>,
    /// File name of the user's own colorizer, when one is used.
    user_model: Option<String>,
    /// The loaded user model is Manga Light Colorizer V6 (512 px, no SAM).
    user_v6: bool,
    /// ... and it runs on the GPU (the user's converted -gpu.tfl).
    user_gpu: bool,
    /// the GPU half of the model is open (V6: every page; ColorUNet: tall pages)
    gpu_on: bool,
}

static INFO: Mutex<Info> = Mutex::new(Info {
    load: Load::NoFolder,
    load_error: None,
    sizes: Sizes { guided: 1152, small: 768 },
    has_reference: false,
    picked: false,
    ref_changed: false,
    stats: Stats {
        last_ms: 0,
        sum_ms: 0,
        count: 0,
        last_w: 0,
        last_h: 0,
        skipped: 0,
        canceled: 0,
        cached: 0,
        cached_ms: 0,
        last_cached: false,
        last: Timing { pre_ms: 0, run_ms: 0, post_ms: 0 },
    },
    busy: None,
    config: RunConfig { threads: 4, xnnpack: false, nnapi: false, spin: false, gpu: false },
    xnnpack: None,
    cache_used: 0,
    last_error: None,
    log: VecDeque::new(),
    user_model: None,
    user_v6: false,
    user_gpu: false,
    gpu_on: false,
});

const LOG_LINES: usize = 60;

fn lock() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn info() -> MutexGuard<'static, Info> {
    INFO.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------- log

pub const LOG_DEBUG: i32 = 3;
pub const LOG_INFO: i32 = 4;
pub const LOG_WARN: i32 = 5;
pub const LOG_ERROR: i32 = 6;

#[cfg(target_os = "android")]
mod logcat {
    use std::ffi::{c_char, CString};
    #[link(name = "log")]
    extern "C" {
        fn __android_log_write(prio: i32, tag: *const c_char, text: *const c_char) -> i32;
    }
    pub fn write(prio: i32, msg: &str) {
        if let Ok(text) = CString::new(msg.replace('\0', " ")) {
            unsafe { __android_log_write(prio, c"CCM".as_ptr(), text.as_ptr()) };
        }
    }
}
#[cfg(not(target_os = "android"))]
mod logcat {
    pub fn write(prio: i32, msg: &str) {
        if prio >= super::LOG_WARN || std::env::var_os("CCM_LOG").is_some() {
            eprintln!("CCM {msg}");
        }
    }
}

/// Local wall-clock time as HH:MM:SS (bionic and glibc both start struct tm with 9 ints).
fn clock() -> String {
    extern "C" {
        fn time(t: *mut i64) -> i64;
        fn localtime_r(t: *const i64, tm: *mut i32) -> *mut i32;
    }
    let mut tm = [0i32; 16];
    unsafe {
        let now = time(std::ptr::null_mut());
        if localtime_r(&now, tm.as_mut_ptr()).is_null() {
            return "--:--:--".into();
        }
    }
    format!("{:02}:{:02}:{:02}", tm[2], tm[1], tm[0])
}

/// Writes to logcat (tag "CCM") and to the in-app log. Warnings and errors also become the
/// "latest error" shown on screen.
pub fn log(prio: i32, msg: &str) {
    logcat::write(prio, msg);
    let line = format!("{} {}{}", clock(), if prio >= LOG_WARN { "! " } else { "" }, msg);
    let mut i = info();
    if i.log.len() >= LOG_LINES {
        i.log.pop_front();
    }
    i.log.push_back(line.clone());
    if prio >= LOG_WARN {
        i.last_error = Some(line);
    }
}

/// files/ccm-diag.txt of the app (set from Java), for lines that should still be there after a
/// restart, such as why a page had nobody to move.
fn diag_path() -> &'static Mutex<Option<PathBuf>> {
    static P: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(None))
}

/// Appends `msg` to ccm-diag.txt (same format and 16 KB limit as the Java side). The caller
/// logs it to the in-app log itself.
pub fn diag(msg: &str) {
    let Some(path) = diag_path().lock().unwrap_or_else(|e| e.into_inner()).clone() else { return };
    if std::fs::metadata(&path).map(|m| m.len() > 16 * 1024).unwrap_or(false) {
        if let Ok(all) = std::fs::read(&path) {
            let _ = std::fs::write(&path, &all[all.len() / 2..]);
        }
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "[{}] {msg}", clock());
    }
}

/// The in-app log, oldest first.
pub fn recent_log() -> String {
    let i = info();
    i.log.iter().cloned().collect::<Vec<_>>().join("\n")
}

/// The latest warning or error with its time, or "" if none.
pub fn last_error() -> String {
    info().last_error.clone().unwrap_or_default()
}

// ---------------------------------------------------------------- settings

pub fn set_model_dir(dir: Option<PathBuf>, threads: i32) {
    let mut s = lock();
    if s.model_dir != dir {
        s.slot = Slot::Unloaded;
    }
    s.model_dir = dir.clone();
    s.config.threads = threads.clamp(1, 8);
    let config = s.config;
    drop(s);
    info().config = config;
    let mut i = info();
    i.load = if dir.is_some() { Load::NotLoaded } else { Load::NoFolder };
    i.load_error = None;
    drop(i);
    motion::set_model_dir(dir.clone());
    log(LOG_INFO, &format!("モデルフォルダ: {}", dir.as_deref().map(|d| d.display().to_string()).unwrap_or("なし".into())));
}

/// The user's own colorizer (None: the bundled ColorUNet). A change unloads the model; it
/// loads again with the next page. Waits for a page in progress, so call it off the UI thread.
pub fn set_user_model(path: Option<PathBuf>) {
    let mut s = lock();
    if s.user_model == path {
        return;
    }
    s.user_model = path.clone();
    s.slot = Slot::Unloaded;
    let has_dir = s.model_dir.is_some();
    drop(s);
    let mut i = info();
    i.stats = Stats::default();
    i.user_model = path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
    if has_dir {
        i.load = Load::NotLoaded;
    }
    i.load_error = None;
    drop(i);
    log(LOG_INFO, &format!("着色モデル: {}", path.as_deref().map(|p| p.display().to_string()).unwrap_or("標準（ColorUNet）".into())));
}

/// Models were added to the folder (downloaded): a failed load is tried again with the next page.
pub fn retry_load() {
    let mut s = lock();
    if !matches!(s.slot, Slot::Failed(_)) {
        return;
    }
    s.slot = Slot::Unloaded;
    let has_dir = s.model_dir.is_some();
    drop(s);
    let mut i = info();
    if has_dir {
        i.load = Load::NotLoaded;
    }
    i.load_error = None;
    drop(i);
    log(LOG_INFO, "着色モデル: 読み込みをやり直す");
}

/// Tells the kind of a model file: "v6" or "colorunet", or the reason it cannot be used.
pub fn probe_model(path: &Path) -> Result<&'static str, String> {
    match colorunet::probe(ORT_LIB, path)? {
        Kind::LightV6 { .. } => Ok("v6"),
        Kind::ColorUnet => Ok("colorunet"),
    }
}

/// How ONNX Runtime runs the model (threads, XNNPACK, spinning). A change unloads the model;
/// it loads again with the next `preload` or page. Waits for a page in progress, so call it off
/// the UI thread.
pub fn set_run_config(config: RunConfig) {
    let config = RunConfig { threads: config.threads.clamp(1, 8), ..config };
    let mut s = lock();
    if s.config == config {
        return;
    }
    s.config = config;
    let had_model = matches!(s.slot, Slot::Ready(_) | Slot::Failed(_));
    s.slot = Slot::Unloaded;
    let has_dir = s.model_dir.is_some();
    drop(s);
    let mut i = info();
    i.config = config;
    i.stats = Stats::default();
    if has_dir {
        i.load = Load::NotLoaded;
    }
    drop(i);
    log(
        LOG_INFO,
        &format!(
            "実行方式: {}{}、スレッド{}、待機{}{}",
            if !config.xnnpack { "CPU標準" } else if config.nnapi { "NNAPI" } else { "XNNPACK" },
            if config.gpu { ["＋着色GPU(FP16)", "＋着色GPU(FP16+FP32計算)", "＋着色GPU(FP32)"][colorunet::GPU_PRECISION.load(std::sync::atomic::Ordering::Relaxed).clamp(0, 2) as usize] } else { "" },
            config.threads,
            if config.spin { "回し続ける" } else { "休む" },
            if had_model { "（モデルを読み直す）" } else { "" }
        ),
    );
    // Load again now (not at the next gray page), so the screen shows the new way (GPU) at once.
    if had_model && COLORING.load(std::sync::atomic::Ordering::Relaxed) {
        std::thread::spawn(preload);
    }
}

/// Folder and size limit (MB) of the disk cache of colors; `limit_mb` 0 turns it off
/// (entries already there are kept until `clear_cache`). Call off the UI thread.
pub fn set_cache(dir: Option<PathBuf>, limit_mb: u64) {
    let limit = limit_mb * 1024 * 1024;
    let mut s = lock();
    let same = matches!((&s.cache, &dir), (Some(c), Some(d)) if c.dir() == d.as_path());
    if same {
        if let Some(c) = s.cache.as_mut() {
            c.set_limit(limit);
        }
    } else {
        s.cache = match dir {
            Some(d) => match Cache::open(d, limit) {
                Ok(c) => Some(c),
                Err(e) => {
                    drop(s);
                    log(LOG_WARN, &tr!("着色の保存先を開けません: {e}", "Cannot open the folder for saved colors: {e}", "无法打开上色的保存位置: {e}"));
                    return;
                }
            },
            None => None,
        };
    }
    let used = s.cache.as_ref().map(|c| c.used()).unwrap_or(0);
    let enabled = s.cache.is_some() && limit > 0;
    drop(s);
    info().cache_used = used;
    log(LOG_INFO, &format!("着色の保存: {}（使用 {}MB）", if enabled { format!("上限 {limit_mb}MB") } else { "オフ".into() }, used / 1024 / 1024));
}

/// Empties the disk cache. Call off the UI thread.
pub fn clear_cache() {
    let mut s = lock();
    if let Some(c) = s.cache.as_mut() {
        c.clear();
    }
    drop(s);
    info().cache_used = 0;
    log(LOG_INFO, "着色の保存を消した");
}

/// Bytes in the disk cache. Never blocks.
pub fn cache_used() -> u64 {
    info().cache_used
}

// ---------------------------------------------------------------- saved data of one book

/// Set while the viewer colorizes a page the reader asked to analyse again: the saved colors
/// are not read (the new ones replace them).
static REDO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_redo(on: bool) {
    REDO.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Which saved files belong to the open book: its keys file (next to the cover features,
/// `<sha1>.keys`) lists them, one per line, "c <key>" for colors and "m <key>" for motion.
/// Only what was saved or used since this list exists is in it.
struct BookKeys {
    file: Option<PathBuf>,
    seen: std::collections::HashSet<(u8, u64)>,
}

fn book_keys() -> std::sync::MutexGuard<'static, BookKeys> {
    static K: std::sync::OnceLock<Mutex<BookKeys>> = std::sync::OnceLock::new();
    K.get_or_init(|| Mutex::new(BookKeys { file: None, seen: Default::default() }))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub fn keys_path(reference: &std::path::Path) -> PathBuf {
    reference.with_extension("keys")
}

fn read_keys(file: &std::path::Path) -> Vec<(u8, u64)> {
    let Ok(text) = std::fs::read_to_string(file) else { return Vec::new() };
    text.lines()
        .filter_map(|l| {
            let (kind, hex) = l.split_once(' ')?;
            let kind = *kind.as_bytes().first()?;
            Some((kind, u64::from_str_radix(hex.trim(), 16).ok()?))
        })
        .filter(|(k, _)| *k == b'c' || *k == b'm')
        .collect()
}

fn open_book_keys(file: Option<PathBuf>) {
    let seen = file.as_deref().map(read_keys).unwrap_or_default().into_iter().collect();
    let mut k = book_keys();
    k.file = file;
    k.seen = seen;
}

/// A saved file (color or motion) was written or used for a page of the open book.
pub fn note_key(kind: u8, key: u64) {
    let mut k = book_keys();
    let Some(file) = k.file.clone() else { return };
    if !k.seen.insert((kind, key)) {
        return;
    }
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&file) {
        use std::io::Write as _;
        let _ = writeln!(f, "{} {key:016x}", kind as char);
    }
}

/// Deletes saved colors and/or motion: of one book (`reference`: its cover-features file) or,
/// with None, everything in the two folders. Pages of the open book are analysed again when
/// shown. Returns the number of files removed. Call off the UI thread.
pub fn clear_saved(reference: Option<&std::path::Path>, color_dir: &std::path::Path, motion_dir: &std::path::Path, color: bool, motion: bool) -> usize {
    let mut removed = 0;
    let mut current_book = true;
    match reference {
        Some(r) => {
            let file = keys_path(r);
            let keys = read_keys(&file);
            let mut keep = Vec::new();
            for (kind, key) in keys {
                let path = match kind {
                    b'c' if color => color_dir.join(format!("{key:016x}.ccmc")),
                    b'm' if motion => motion_dir.join(format!("{key:016x}.txt")),
                    _ => {
                        keep.push((kind, key));
                        continue;
                    }
                };
                if std::fs::remove_file(path).is_ok() {
                    removed += 1;
                }
            }
            let text: String = keep.iter().map(|(k, v)| format!("{} {v:016x}\n", *k as char)).collect();
            if keep.is_empty() {
                let _ = std::fs::remove_file(&file);
            } else {
                let _ = std::fs::write(&file, text);
            }
            let mut k = book_keys();
            current_book = k.file.as_deref() == Some(file.as_path());
            if current_book {
                k.seen.retain(|(kind, _)| !((*kind == b'c' && color) || (*kind == b'm' && motion)));
            }
        }
        None => {
            for (dir, ext, on) in [(color_dir, "ccmc", color), (motion_dir, "txt", motion)] {
                if !on {
                    continue;
                }
                let Ok(rd) = std::fs::read_dir(dir) else { continue };
                for e in rd.flatten() {
                    if e.path().extension().is_some_and(|x| x == ext) && std::fs::remove_file(e.path()).is_ok() {
                        removed += 1;
                    }
                }
            }
            book_keys().seen.retain(|(kind, _)| !((*kind == b'c' && color) || (*kind == b'm' && motion)));
        }
    }
    if color {
        let mut s = lock();
        if let Some(c) = s.cache.as_mut() {
            c.rescan();
            let used = c.used();
            drop(s);
            info().cache_used = used;
        }
    }
    if motion && current_book {
        motion::forget_results();
    }
    log(
        LOG_INFO,
        &format!(
            "保存を消した: {}の{}（{removed}件）",
            if reference.is_some() { "この作品" } else { "全部" },
            match (color, motion) {
                (true, true) => "着色と動き",
                (true, false) => "着色",
                _ => "動き",
            }
        ),
    );
    removed
}

/// 「このページを解析し直す」 for motion: the page's saved motion is deleted and it is analysed again.
pub fn redo_motion_page(page: i32) {
    motion::redo_page(page);
}

pub fn set_sizes(guided: usize, small: usize) {
    let sizes = Sizes { guided: guided.max(64), small: (small.max(32) / 32) * 32 };
    let mut s = lock();
    s.sizes = sizes;
    if let Slot::Ready(engine) = &mut s.slot {
        engine.sizes = sizes;
    }
    drop(s);
    info().sizes = sizes;
}

/// Switches to another book: `path` is where its cover features are kept (loaded if present).
pub fn set_book(path: Option<PathBuf>) {
    open_book_keys(path.as_deref().map(keys_path));
    let mut s = lock();
    // The page the reader chose wins over the cover (or the first color page).
    let picked = path.as_deref().and_then(|p| read_reference(&picked_path(p)));
    let from_pick = picked.is_some();
    s.reference = picked.or_else(|| path.as_deref().and_then(read_reference));
    s.book_ref = path;
    let has = s.reference.is_some();
    drop(s);
    let mut i = info();
    i.has_reference = has;
    i.picked = from_pick;
    i.ref_changed = false;
    drop(i);
    motion::clear_book();
}

/// The color features of a page the reader chose for a book, next to the book's own ones
/// (`reference`), which stay for when the choice is given back.
fn picked_path(reference: &Path) -> PathBuf {
    reference.with_extension("picked")
}

fn read_reference(path: &Path) -> Option<Reference> {
    std::fs::read(path).ok().and_then(|b| Reference::from_bytes(&b).ok())
}

/// The open book's colors follow a page the reader chose.
pub fn has_picked() -> bool {
    info().picked
}

pub const PICK_NOT_COLOR: i32 = 0;
pub const PICK_OK: i32 = 1;
/// The model in use does not follow a reference (the user's own model), or it is not there.
pub const PICK_NO_MODEL: i32 = 2;

/// The colored part of a page as (first column, width): all of it, or one half of a spread.
fn color_part(px: &[u8], w: usize, h: usize, stride: usize) -> Option<(usize, usize)> {
    let sc = scene::inspect(px, w, h, stride)?;
    if w as f64 / h as f64 >= 1.14 && sc.left_color != sc.right_color {
        let half = w / 2;
        let (x, cw) = if sc.left_color { (0, half) } else { (half, w - half) };
        return scene::inspect(&px[x * 4..], cw, h, stride).is_some_and(|c| c.reference_eligible).then_some((x, cw));
    }
    sc.reference_eligible.then_some((0, w))
}

/// The colors of `book` (its cover-features file) follow this page from now on, saved for the
/// next time too. PICK_*, or RESULT_ERROR (also when another book was opened meanwhile).
/// Blocks while a page is being colorized, so call it off the UI thread.
pub fn pick_reference(book: &Path, px: &[u8], w: usize, h: usize, stride: usize) -> i32 {
    let mut s = lock();
    if s.book_ref.as_deref() != Some(book) {
        return RESULT_ERROR;
    }
    let Some((x, cw)) = color_part(px, w, h, stride) else {
        return PICK_NOT_COLOR;
    };
    ensure_loaded(&mut s);
    let Slot::Ready(engine) = &s.slot else {
        return PICK_NO_MODEL;
    };
    if !engine.has_encoder() {
        return PICK_NO_MODEL;
    }
    let saved = engine
        .reference_rgba(&px[x * 4..], cw, h, stride, Cancel::NONE)
        .and_then(|r| save_reference(&picked_path(book), &r).map(|()| r));
    match saved {
        Ok(r) => {
            s.reference = Some(r);
            let mut i = info();
            i.has_reference = true;
            i.picked = true;
            i.ref_changed = true;
            drop(i);
            log(LOG_INFO, "作品の色の基準: 選んだページの色にした");
            PICK_OK
        }
        Err(e) => {
            log(LOG_ERROR, &tr!("選んだページの色を覚えられません: {e}", "Cannot learn the colors of the chosen page: {e}", "无法记住所选页的颜色: {e}"));
            RESULT_ERROR
        }
    }
}

/// Gives the choice back: the cover's (or first color page's) colors again, if known.
pub fn unpick_reference(book: &Path) -> bool {
    let mut s = lock();
    if s.book_ref.as_deref() != Some(book) {
        return false;
    }
    let path = picked_path(book);
    if let Err(e) = std::fs::remove_file(&path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            log(LOG_ERROR, &tr!("選んだ色の基準を消せません: {e}", "Cannot remove the chosen colors: {e}", "无法删除所选的颜色基准: {e}"));
            return false;
        }
    }
    s.reference = read_reference(book);
    let has = s.reference.is_some();
    let mut i = info();
    i.has_reference = has;
    i.picked = false;
    i.ref_changed = true;
    drop(i);
    log(LOG_INFO, "作品の色の基準: 選んだページをやめた");
    true
}

/// A page is being colorized right now (the motion analysis waits for it).
pub fn colorize_busy() -> bool {
    info().busy.is_some()
}

pub fn has_reference() -> bool {
    info().has_reference
}

/// True once after a reference was learned for the current book.
pub fn take_reference_changed() -> bool {
    std::mem::take(&mut info().ref_changed)
}

fn ensure_loaded(s: &mut State) {
    if !matches!(s.slot, Slot::Unloaded) {
        return;
    }
    let Some(dir) = s.model_dir.clone() else {
        return;
    };
    info().load = Load::Loading;
    let start = Instant::now();
    let user = s.user_model.clone();
    let model = match &user {
        Some(p) => Some(p.clone()).filter(|p| p.is_file()),
        None => MODEL_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file()),
    };
    let encoder = ENCODER_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file());
    let model_name = model
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    s.slot = match model {
        None if user.is_some() => Slot::Failed(tr!("自分のモデルが見つかりません: {}", "Your own model was not found: {}", "找不到自己的模型: {}", user.as_deref().map(|p| p.display().to_string()).unwrap_or_default())),
        None => Slot::Failed(format!("{MISSING}: {}", dir.display())),
        Some(model) if user.is_some() => match Engine::load_user(ORT_LIB, &model, &dir.join(NULL_TOKENS), s.config) {
            Ok(mut engine) => {
                engine.sizes = s.sizes;
                Slot::Ready(engine)
            }
            Err(e) => Slot::Failed(e),
        },
        Some(model) => match Engine::load(ORT_LIB, &model, encoder.as_deref(), &dir.join(NULL_TOKENS), s.config) {
            Ok(mut engine) => {
                engine.sizes = s.sizes;
                Slot::Ready(engine)
            }
            Err(e) => Slot::Failed(e),
        },
    };
    let mut i = info();
    match &s.slot {
        Slot::Ready(e) => {
            i.load = Load::Ready { encoder: e.has_encoder() };
            i.user_v6 = matches!(e.kind, Kind::LightV6 { .. });
            i.user_gpu = i.user_v6 && e.on_gpu();
            i.gpu_on = e.on_gpu();
            i.load_error = None;
            i.xnnpack = e.xnnpack.clone();
            drop(i);
            let accel = if s.config.nnapi { "NNAPI" } else { "XNNPACK" };
            let ep = match &e.xnnpack {
                None => "CPU標準".to_string(),
                Some(Ok(())) => accel.to_string(),
                Some(Err(why)) => format!("CPU標準（{accel}は使えない: {why}）"),
            };
            let gpu = match &e.gpu_state {
                None => String::new(),
                Some(Ok(())) if matches!(e.kind, Kind::LightV6 { .. }) => "、GPU".to_string(),
                Some(Ok(())) => "、縦長のページはGPU".to_string(),
                Some(Err(why)) => format!("、GPUは使えない: {why}"),
            };
            log(
                LOG_INFO,
                &format!("モデル読み込み {}ms（{model_name}、{ep}{gpu}、スレッド{}）", start.elapsed().as_millis(), s.config.threads),
            );
            if matches!(e.xnnpack, Some(Err(_))) {
                log(LOG_WARN, &tr!("{accel}は使えないため、CPU標準で動かしています", "{accel} is not available, so the standard CPU is used", "{accel}不可用，正在使用标准CPU"));
            }
        }
        Slot::Failed(e) => {
            i.load = Load::Failed;
            i.load_error = Some(e.clone());
            drop(i);
            // まだダウンロードしていないだけなら警告にしない
            log(if e.starts_with(MISSING) { LOG_INFO } else { LOG_ERROR }, &tr!("モデル読み込み失敗: {e}", "Could not load the model: {e}", "模型加载失败: {e}"));
        }
        Slot::Unloaded => {}
    }
}

/// XNNPACK trial of the page colorizer, meant for a separate process (see `motion::xnn_trial`):
/// loads it with XNNPACK and colorizes a made-up page at the app's sizes. Same answers.
/// 「GPU診断」の着色: 方式（cpu / xnnpack / nnapi）ごとに読み込みと3回の着色の時間。
pub fn diag_color(dir: &Path, method: &str, threads: i32, guided: usize, small: usize) -> String {
    let t0 = Instant::now();
    let mut times = Vec::new();
    let mut fell_back = None;
    let r = (|| {
        let model = MODEL_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file()).ok_or("モデルがありません")?;
        let config = RunConfig { threads: threads.clamp(1, 8), xnnpack: method != "cpu", nnapi: method == "nnapi", spin: false, gpu: false };
        crash::stage("モデルを読み込んで組み込む");
        let mut engine = Engine::load(ORT_LIB, &model, None, &dir.join(NULL_TOKENS), config)?;
        if let Some(Err(e)) = &engine.xnnpack {
            fell_back = Some(e.clone());
        }
        engine.sizes = Sizes { guided: guided.max(64), small: (small.max(32) / 32) * 32 };
        times.push(t0.elapsed().as_millis());
        crash::stage("動かす");
        let (w, h) = (1115usize, 1672usize);
        let page: Vec<u8> = motion::trial_page(w, h).iter().flat_map(|v| [*v, *v, *v, 255]).collect();
        for _ in 0..3 {
            let mut px = page.clone();
            let t = Instant::now();
            engine.colorize_rgba(&mut px, w, h, w * 4, None, Cancel::NONE)?;
            times.push(t.elapsed().as_millis());
        }
        Ok::<_, String>(())
    })();
    motion::diag_line(r, &times, "", fell_back)
}

pub fn xnn_trial_color(dir: &Path, threads: i32, guided: usize, small: usize, nnapi: bool) -> String {
    let result = (|| {
        let model = MODEL_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file()).ok_or("モデルがありません")?;
        let config = RunConfig { threads: threads.clamp(1, 8), xnnpack: true, nnapi, spin: false, gpu: false };
        crash::stage("モデルを読み込んで組み込む");
        let mut engine = Engine::load(ORT_LIB, &model, None, &dir.join(NULL_TOKENS), config)?;
        crash::stage("1回動かす");
        if let Some(Err(e)) = &engine.xnnpack {
            return Ok(Some(e.clone()));
        }
        engine.sizes = Sizes { guided: guided.max(64), small: (small.max(32) / 32) * 32 };
        let (w, h) = (1115usize, 1672usize);
        let mut px: Vec<u8> = motion::trial_page(w, h).iter().flat_map(|v| [*v, *v, *v, 255]).collect();
        engine.colorize_rgba(&mut px, w, h, w * 4, None, Cancel::NONE)?;
        Ok::<_, String>(None)
    })();
    match result {
        Ok(None) => "ok".into(),
        Ok(Some(e)) => format!("cpu: {e}"),
        Err(e) => format!("error: {e}"),
    }
}

/// GPU trial of the page colorizer (separate process): the made-up page on the GPU (LiteRT)
/// and on the CPU (ONNX Runtime), compared. "ok" only when the colors match and the GPU is
/// clearly faster; "error: …" otherwise.
/// GPU precisions to try for the page colorizer, in order (LiteRtModel::open_with).
const GPU_PRECISION_NAMES: [&str; 3] = ["FP16", "FP16+FP32計算", "FP32"];

/// The colorizer's GPU trial: compares the GPU answer with the CPU (ORT) on the trial page, trying
/// FP16 first, then FP16 with FP32 math, then FP32. Returns "ok" (FP16), "ok:1" / "ok:2" (the
/// precision that matched), or "error: …". With `all`, tries every precision, opens each twice (the
/// second open reads the saved GPU program) and returns a report line instead.
pub fn gpu_trial_color(dir: &Path, threads: i32, all: bool) -> String {
    let mut report: Vec<String> = Vec::new();
    let r = (|| {
        let model = MODEL_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file()).ok_or("モデルがありません")?;
        let (w, h) = (1115usize, 1672usize);
        let gray: Vec<f32> = motion::trial_page(w, h).iter().map(|v| *v as f32 / 255.).collect();
        let sizes = Sizes { guided: colorunet::GPU_SIZES.0, small: colorunet::GPU_SIZES.2 };
        let config = RunConfig { threads: threads.clamp(1, 8), xnnpack: false, nnapi: false, spin: false, gpu: false };
        let mut timing = colorunet::Timing::default();
        crash::stage("CPUで答えを作る");
        let mut c = Engine::load(ORT_LIB, &model, None, &dir.join(NULL_TOKENS), config)?;
        c.sizes = sizes;
        let t2 = Instant::now();
        let want = c.predict(&gray, w, h, None, Cancel::NONE, &mut timing)?;
        let cpu_ms = t2.elapsed().as_millis();
        drop(c);
        let mut last = String::new();
        let mut chosen: Option<i32> = None;
        // The check (`all`) leaves FP32 out: opening it twice ran a small tablet out of memory
        // (Tab P11, 12-15). The trial still tries it last.
        let tries = if all { 2 } else { GPU_PRECISION_NAMES.len() as i32 };
        for p in 0..tries {
            let name = GPU_PRECISION_NAMES[p as usize];
            colorunet::GPU_PRECISION.store(p, std::sync::atomic::Ordering::Relaxed);
            let opens = if all { 2 } else { 1 };
            let mut loads = Vec::new();
            let mut result: Result<(u128, f64), String> = Err(String::new());
            for k in 0..opens {
                crash::stage(&format!("GPU {name} を読み込んで組み込む（{}回目）", k + 1));
                let mut g = match Engine::load(ORT_LIB, &model, None, &dir.join(NULL_TOKENS), RunConfig { gpu: true, ..config }) {
                    Ok(g) => g,
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                };
                if let Some(Err(e)) = &g.gpu_state {
                    result = Err(e.clone());
                    break;
                }
                loads.push(g.gpu_load_ms);
                g.sizes = sizes;
                crash::stage(&format!("GPU {name} で動かす"));
                let _ = g.predict(&gray, w, h, None, Cancel::NONE, &mut timing)?;
                let t1 = Instant::now();
                let got = g.predict(&gray, w, h, None, Cancel::NONE, &mut timing)?;
                let gpu_ms = t1.elapsed().as_millis();
                if want.rgb.len() != got.rgb.len() {
                    result = Err(format!("GPUの答えの大きさが違う（{}、CPU {}）", got.rgb.len(), want.rgb.len()));
                    break;
                }
                let n = want.rgb.len() as f64;
                let mean = want.rgb.iter().zip(&got.rgb).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / n;
                result = Ok((gpu_ms, mean));
            }
            let loads_s = loads.iter().map(|v| format!("{:.1}秒", *v as f32 / 1000.)).collect::<Vec<_>>().join("・");
            match result {
                Ok((gpu_ms, mean)) => {
                    let line = format!("GPUの試し 着色 {name}: 読み込み {loads_s}、1枚 GPU {gpu_ms}ms・CPU {cpu_ms}ms、色の差 平均{mean:.4}");
                    log(LOG_INFO, &line);
                    report.push(format!("{name} 読込{loads_s} GPU{gpu_ms}ms CPU{cpu_ms}ms 差{mean:.4}"));
                    if !(mean < 0.02) {
                        last = format!("Model produced different colors (GPUとCPUの差 平均{mean:.4}、{name})");
                    } else if gpu_ms * 10 > cpu_ms * 8 {
                        last = format!("GPUが速くない（{gpu_ms}ms、CPU {cpu_ms}ms、{name}）");
                    } else if !all {
                        return Ok(p);
                    } else {
                        chosen.get_or_insert(p);
                    }
                }
                Err(e) => {
                    log(LOG_WARN, &format!("GPUの試し 着色 {name}: {e}"));
                    report.push(format!("{name} だめ: {e}"));
                    last = e;
                }
            }
        }
        chosen.ok_or(last)
    })();
    colorunet::GPU_PRECISION.store(0, std::sync::atomic::Ordering::Relaxed);
    if all {
        let head = match &r {
            Ok(p) => format!("ok 使うのは{}", GPU_PRECISION_NAMES[*p as usize]),
            Err(e) => format!("error: {e}"),
        };
        return format!("{head}（{}）", report.join(" / "));
    }
    match r {
        Ok(0) => "ok".into(),
        Ok(p) => format!("ok:{p}"),
        Err(e) => format!("error: {e}"),
    }
}

/// GPU trial of the user's own V6 (separate process): the made-up page on the GPU (their
/// `<name>-gpu.tfl`) and on the CPU (their .onnx), compared like `gpu_trial_color`. FP32 is not
/// tried (it needs too much memory on small tablets).
/// `all` (GPU診断): try both precisions and answer every result in one line.
pub fn gpu_trial_v6(model: &Path, threads: i32, all: bool) -> String {
    let dir = model.parent().unwrap_or(Path::new("."));
    let mut notes: Vec<String> = Vec::new();
    let mut first_ok: Option<i32> = None;
    let r = (|| {
        let (w, h) = (1115usize, 1672usize);
        let gray: Vec<f32> = motion::trial_page(w, h).iter().map(|v| *v as f32 / 255.).collect();
        let config = RunConfig { threads: threads.clamp(1, 8), xnnpack: false, nnapi: false, spin: false, gpu: false };
        let mut timing = colorunet::Timing::default();
        crash::stage("V6 CPUで答えを作る");
        let c = Engine::load_user(ORT_LIB, model, &dir.join(NULL_TOKENS), config)?;
        if !matches!(c.kind, Kind::LightV6 { .. }) {
            return Err("V6ではないモデル".to_string());
        }
        let t2 = Instant::now();
        let want = c.predict(&gray, w, h, None, Cancel::NONE, &mut timing)?;
        let cpu_ms = t2.elapsed().as_millis();
        drop(c);
        let mut last = String::new();
        for p in 0..2i32 {
            let name = GPU_PRECISION_NAMES[p as usize];
            colorunet::GPU_PRECISION.store(p, std::sync::atomic::Ordering::Relaxed);
            crash::stage(&format!("V6 GPU {name} を読み込んで組み込む"));
            let g = Engine::load_user(ORT_LIB, model, &dir.join(NULL_TOKENS), RunConfig { gpu: true, ..config })?;
            if let Some(Err(e)) = &g.gpu_state {
                log(LOG_WARN, &format!("GPUの試し V6 {name}: {e}"));
                notes.push(format!("{name} 開けない: {e}"));
                last = e.clone();
                continue;
            }
            crash::stage(&format!("V6 GPU {name} で動かす"));
            // v0.4.1: the first run is timed too; when it is already fast enough the second run is
            // skipped (about 11 s less on a Tab P11, where the whole trial took 92 s)
            let t0 = Instant::now();
            let mut got = g.predict(&gray, w, h, None, Cancel::NONE, &mut timing)?;
            let mut gpu_ms = t0.elapsed().as_millis();
            if gpu_ms * 10 > cpu_ms * 8 || all {
                let t1 = Instant::now();
                got = g.predict(&gray, w, h, None, Cancel::NONE, &mut timing)?;
                gpu_ms = t1.elapsed().as_millis();
            }
            if want.rgb.len() != got.rgb.len() {
                last = format!("GPUの答えの大きさが違う（{}、CPU {}）", got.rgb.len(), want.rgb.len());
                continue;
            }
            let n = want.rgb.len() as f64;
            let mean = want.rgb.iter().zip(&got.rgb).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / n;
            log(LOG_INFO, &format!("GPUの試し V6 {name}: 読み込み {:.1}秒、1枚 GPU {gpu_ms}ms・CPU {cpu_ms}ms、色の差 平均{mean:.4}", g.gpu_load_ms as f32 / 1000.));
            notes.push(format!("{name} 読込{:.1}秒 GPU{gpu_ms}ms CPU{cpu_ms}ms 差{mean:.4}", g.gpu_load_ms as f32 / 1000.));
            if !(mean < 0.02) {
                last = format!("Model produced different colors (GPUとCPUの差 平均{mean:.4}、{name})");
            } else if gpu_ms * 10 > cpu_ms * 8 {
                last = format!("GPUが速くない（{gpu_ms}ms、CPU {cpu_ms}ms、{name}）");
            } else if all {
                first_ok.get_or_insert(p);
            } else {
                return Ok(p);
            }
        }
        first_ok.ok_or(last)
    })();
    colorunet::GPU_PRECISION.store(0, std::sync::atomic::Ordering::Relaxed);
    let head = match r {
        Ok(0) => "ok".to_string(),
        Ok(p) => format!("ok:{p}"),
        Err(e) => format!("error: {e}"),
    };
    if all && !notes.is_empty() {
        format!("{head}（{}）", notes.join(" / "))
    } else {
        head
    }
}

/// Loads the model now. Call on a background thread (it takes seconds on a tablet).
pub fn preload() {
    let mut s = lock();
    ensure_loaded(&mut s);
}

fn save_reference(path: &Path, r: &Reference) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, r.to_bytes()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Learns the book's cover features from a color page, once per book. Returns true if learned.
fn learn(s: &mut State, px: &[u8], w: usize, h: usize, stride: usize, cancel: Cancel) -> bool {
    if s.reference.is_some() || s.book_ref.is_none() {
        return false;
    }
    let Slot::Ready(engine) = &s.slot else {
        return false;
    };
    if !engine.has_encoder() {
        return false;
    }
    let start = Instant::now();
    match engine.reference_rgba(px, w, h, stride, cancel) {
        Ok(r) => {
            if let Some(path) = &s.book_ref {
                if let Err(e) = save_reference(path, &r) {
                    log(LOG_WARN, &tr!("表紙参照を保存できません: {e}", "Cannot save the cover reference: {e}", "无法保存封面参考: {e}"));
                }
            }
            s.reference = Some(r);
            {
                let mut i = info();
                i.has_reference = true;
                i.ref_changed = true;
            }
            log(LOG_INFO, &format!("表紙の色を覚えた {}ms", start.elapsed().as_millis()));
            true
        }
        Err(e) if e == ort::CANCELED => false,
        Err(e) => {
            log(LOG_ERROR, &tr!("表紙参照エラー: {e}", "Cover reference error: {e}", "封面参考错误: {e}"));
            false
        }
    }
}

/// Offers a page (the cover, or any page) as a reference source. Returns true if it was a
/// color page and the book's features were learned from it. Blocks while a page is being
/// colorized, so call it off the UI thread.
pub fn learn_reference(px: &[u8], w: usize, h: usize, stride: usize) -> bool {
    let mut s = lock();
    ensure_loaded(&mut s);
    if s.reference.is_some() {
        return false;
    }
    match scene::inspect(px, w, h, stride) {
        Some(sc) if sc.reference_eligible => learn(&mut s, px, w, h, stride, Cancel::NONE),
        _ => false,
    }
}

/// Colorizes an RGBA8888 buffer in place. Returns one of the RESULT_* values. Like the desktop
/// app, pages already in color are left alone (and teach the book's colors), and in a spread
/// with one color half only the other half is colored. Never waits for the engine: if another
/// call holds it, returns RESULT_BUSY; if the model is not loaded yet, RESULT_NOT_READY.
pub fn colorize_rgba(px: &mut [u8], w: usize, h: usize, stride: usize, cancel: Cancel) -> i32 {
    // Motion alone: the page still goes through here (its gray copy went to the motion
    // analysis first), but is left uncolored.
    if !COLORING.load(std::sync::atomic::Ordering::Relaxed) {
        return RESULT_SKIPPED;
    }
    let mut guard = match STATE.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return RESULT_BUSY,
    };
    let s = &mut *guard;
    if let Slot::Failed(why) = &s.slot {
        // Not downloaded yet: leave the page gray (the viewer says where to get the models).
        if why.starts_with(MISSING) {
            info().stats.skipped += 1;
            return RESULT_SKIPPED;
        }
        drop(guard);
        return if dummy_tint(px, w, h, stride) { RESULT_DUMMY } else { RESULT_ERROR };
    }
    let loaded = matches!(s.slot, Slot::Ready(_));
    let scene = scene::inspect(px, w, h, stride);
    let (x0, cw) = match &scene {
        Some(sc) if sc.blank => {
            info().stats.skipped += 1;
            return RESULT_SKIPPED;
        }
        // A page already in color is left alone. With the model loaded it also teaches the book's
        // colors (below); the model is not loaded just for that (a book of color pictures would
        // load it for nothing). A spread with one gray half still needs the model.
        Some(sc) if sc.is_color && !loaded => {
            let wide = w as f64 / h as f64 >= 1.14;
            if wide && sc.left_color != sc.right_color {
                return RESULT_NOT_READY;
            }
            info().stats.skipped += 1;
            return RESULT_SKIPPED;
        }
        Some(sc) if sc.is_color => {
            let wide = w as f64 / h as f64 >= 1.14;
            let mixed = wide && sc.left_color != sc.right_color;
            let half = w / 2;
            let (cx, ccw, gx, gw) = if sc.left_color { (0, half, half, w - half) } else { (half, w - half, 0, half) };
            if sc.reference_eligible || mixed {
                let (lx, lw) = if mixed { (cx, ccw) } else { (0, w) };
                let src = &px[lx * 4..];
                let eligible = !mixed
                    || scene::inspect(src, lw, h, stride).is_some_and(|c| c.reference_eligible);
                if eligible {
                    learn(s, src, lw, h, stride, cancel);
                }
            }
            if !mixed {
                info().stats.skipped += 1;
                return RESULT_SKIPPED;
            }
            (gx, gw)
        }
        _ => (0, w),
    };
    let region = &mut px[x0 * 4..];
    let start = Instant::now();
    let source_gray = colorunet::luminance(region, cw, h, stride);
    let threads = s.config.threads;
    let key = cache_context(s).map(|context| cache::key(&source_gray, cw, h, context));

    // 「このページを解析し直す」: the saved colors of this page are not used (and are replaced).
    let redo = REDO.load(std::sync::atomic::Ordering::Relaxed);
    // A page seen before: its colors come from the disk, the model is not needed.
    if let (Some(key), Some(cache), false) = (key, s.cache.as_ref(), redo) {
        if let Some(p) = cache.get(key) {
            note_key(b'c', key);
            return match colorunet::compose(region, cw, h, stride, &source_gray, &p, threads, cancel) {
                Ok(()) => {
                    let ms = start.elapsed().as_millis() as u64;
                    let mut i = info();
                    let st = &mut i.stats;
                    st.cached += 1;
                    st.cached_ms += ms;
                    st.last_cached = true;
                    st.last_ms = ms;
                    st.last_w = cw;
                    st.last_h = h;
                    drop(i);
                    log(LOG_DEBUG, &format!("保存から着色 {cw}x{h} {ms}ms"));
                    RESULT_MODEL
                }
                Err(e) if e == ort::CANCELED => RESULT_CANCELED,
                Err(e) => {
                    log(LOG_ERROR, &tr!("保存からの着色エラー {cw}x{h}: {e}", "Error coloring from saved data {cw}x{h}: {e}", "从保存数据上色出错 {cw}x{h}: {e}"));
                    RESULT_ERROR
                }
            };
        }
    }
    if !loaded {
        return RESULT_NOT_READY;
    }

    info().busy = Some((cw, h));
    let reference = s.reference.clone();
    let Slot::Ready(engine) = &s.slot else {
        return RESULT_ERROR;
    };
    let mut timing = Timing { pre_ms: start.elapsed().as_millis() as u64, ..Timing::default() };
    let predicted = engine.predict(&source_gray, cw, h, reference.as_ref(), cancel, &mut timing);
    // v0.4.1: a finished prediction is saved even when the page is given up just after (a page
    // turn during a GPU run, which cannot be stopped): the next try comes from the disk.
    let mut saved = false;
    if let (Ok(p), Some(key), Some(cache), true) = (&predicted, key, s.cache.as_mut(), cancel.is_set()) {
        if cache.put(key, p).is_ok() {
            info().cache_used = cache.used();
            note_key(b'c', key);
            saved = true;
            log(LOG_DEBUG, &format!("着色は中断されたが結果を保存 {cw}x{h}"));
        }
    }
    let result = predicted.and_then(|p| {
        let post = Instant::now();
        colorunet::compose(region, cw, h, stride, &source_gray, &p, threads, cancel)?;
        timing.post_ms += post.elapsed().as_millis() as u64;
        Ok(p)
    });
    let ms = start.elapsed().as_millis() as u64;
    let mut i = info();
    i.busy = None;
    match result {
        Ok(p) => {
            let st = &mut i.stats;
            st.last_ms = ms;
            st.sum_ms += ms;
            st.count += 1;
            st.last_w = cw;
            st.last_h = h;
            st.last_cached = false;
            st.last = timing;
            drop(i);
            log(
                LOG_DEBUG,
                &format!(
                    "着色 {cw}x{h} {ms}ms（準備{} 推論{} 仕上げ{}）{}",
                    timing.pre_ms,
                    timing.run_ms,
                    timing.post_ms,
                    if reference.is_some() { " 表紙参照" } else { "" }
                ),
            );
            if let (Some(key), Some(cache), false) = (key, s.cache.as_mut(), saved) {
                match cache.put(key, &p) {
                    Ok(()) => {
                        info().cache_used = cache.used();
                        note_key(b'c', key);
                    }
                    Err(e) => log(LOG_WARN, &tr!("着色を保存できません: {e}", "Cannot save the colors: {e}", "无法保存上色结果: {e}")),
                }
            }
            RESULT_MODEL
        }
        Err(e) if e == ort::CANCELED => {
            i.stats.canceled += 1;
            drop(i);
            log(LOG_DEBUG, &format!("着色を中断 {cw}x{h} {ms}ms"));
            RESULT_CANCELED
        }
        Err(e) => {
            drop(i);
            log(LOG_ERROR, &tr!("着色エラー {cw}x{h}: {e}", "Coloring error {cw}x{h}: {e}", "上色错误 {cw}x{h}: {e}"));
            RESULT_ERROR
        }
    }
}

/// What the disk cache key depends on besides the page: the model file, the prediction sizes
/// and the cover reference. None when the cache is off or no model file is there yet.
fn cache_context(s: &State) -> Option<u64> {
    s.cache.as_ref()?;
    let dir = s.model_dir.as_ref()?;
    let model = match &s.user_model {
        Some(p) => p.clone(),
        None => MODEL_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file())?,
    };
    let len = std::fs::metadata(&model).ok()?.len();
    let mut h = cache::fnv(0, model.file_name()?.to_string_lossy().as_bytes());
    h = cache::fnv(h, &len.to_le_bytes());
    if s.user_model.is_some() {
        // A user's V6 runs at its own size (not `sizes`); keep its pages apart from ColorUNet's.
        h = cache::fnv(h, format!("user/v6-{}-nosam", colorunet::V6_SIDE).as_bytes());
    }
    h = cache::fnv(h, &(s.sizes.guided as u64).to_le_bytes());
    h = cache::fnv(h, &(s.sizes.small as u64).to_le_bytes());
    Some(match &s.reference {
        Some(r) => cache::fnv(h, &r.to_bytes()),
        None => cache::fnv(h, b"no-reference"),
    })
}

/// Stops the inference in progress for viewer `tag` (the cache index). Any thread.
pub fn cancel(tag: i32) -> bool {
    ort::terminate_active(tag)
}

/// Placeholder when the model cannot be loaded: maps luminance onto a warm paper-to-ink ramp
/// so a colorized page is obvious at a glance.
pub fn dummy_tint(px: &mut [u8], w: usize, h: usize, stride: usize) -> bool {
    if w == 0 || h == 0 || stride < w * 4 || px.len() < stride * (h - 1) + w * 4 {
        return false;
    }
    for y in 0..h {
        for p in px[y * stride..y * stride + w * 4].chunks_exact_mut(4) {
            let l = (299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2])) / 1000;
            p[0] = l as u8;
            p[1] = (l * 228 / 255) as u8;
            p[2] = (l * 196 / 255) as u8;
        }
    }
    true
}

/// One line describing the model state. Never blocks.
pub fn status() -> String {
    let i = info();
    let sizes = format!("{}/{}px", i.sizes.guided, i.sizes.small);
    match i.load {
        Load::NoFolder => tr!("モデル準備中", "Preparing the models", "正在准备模型"),
        Load::NotLoaded => tr!("モデル読み込み待ち（{sizes}）", "Waiting to load the model ({sizes})", "等待加载模型（{sizes}）"),
        Load::Loading => tr!("モデル読み込み中（{sizes}）", "Loading the model ({sizes})", "正在加载模型（{sizes}）"),
        Load::Ready { encoder } => {
            let cover = if !encoder {
                tr!("表紙参照なし", "no cover reference", "无封面参考")
            } else if i.has_reference {
                tr!("表紙参照あり", "with cover reference", "有封面参考")
            } else {
                tr!("表紙参照待ち", "waiting for the cover reference", "等待封面参考")
            };
            match &i.user_model {
                Some(name) if i.user_v6 => tr!("自分のモデル {name} 読み込み済み（V6・512px・{}）", "Your own model {name} loaded (V6, 512px, {})", "自己的模型 {name} 已加载（V6・512px・{}）", if i.user_gpu { "GPU" } else { "CPU" }),
                Some(name) => tr!("自分のモデル {name} 読み込み済み（CPU）", "Your own model {name} loaded (CPU)", "自己的模型 {name} 已加载（CPU）"),
                None => tr!("ColorUNet 読み込み済み（{sizes}、{cover}）", "ColorUNet loaded ({sizes}, {cover})", "ColorUNet 已加载（{sizes}、{cover}）"),
            }
        }
        Load::Failed if i.load_error.as_deref().is_some_and(|e| e.starts_with(MISSING)) => {
            tr!("着色モデルがまだありません（メニューの「AIモデルのダウンロード」から入れてください）", "There is no coloring model yet (get it from \"Download AI models\" in the menu)", "还没有上色模型（请从菜单的“下载 AI 模型”获取）")
        }
        Load::Failed => tr!("仮の着色: {}", "Temporary colors: {}", "临时上色: {}", lang::load_error(i.load_error.as_deref().unwrap_or_default(), MISSING)),
    }
}

/// One line for the on-screen timer. Never blocks.
pub fn stats() -> String {
    let m = motion::stats();
    if !COLORING.load(std::sync::atomic::Ordering::Relaxed) {
        return m;
    }
    let c = color_stats();
    if m.is_empty() {
        c
    } else {
        format!("{c}\n{m}")
    }
}

/// AI coloring on or off. With it off and the motion on, pages still pass the colorize step
/// (which hands them to the motion analysis) and come back gray.
static COLORING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_coloring(on: bool) {
    COLORING.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// For the gauges on screen: [state (0 off, 1 loading, 2 idle, 3 colouring, 4 failed),
/// last page in ms, how (0 CPU, 1 XNNPACK, 2 NNAPI, 3 GPU)].
pub fn color_gauge() -> [i32; 3] {
    if !COLORING.load(std::sync::atomic::Ordering::Relaxed) {
        return [0; 3];
    }
    let i = info();
    let state = match i.load {
        Load::Failed => 4,
        Load::Loading | Load::NoFolder => 1,
        // not loaded yet or put away while idle: it loads when a gray page comes
        Load::NotLoaded => 2,
        Load::Ready { .. } if i.busy.is_some() => 3,
        Load::Ready { .. } => 2,
    };
    let ready = matches!(i.load, Load::Ready { .. });
    let how = match &i.xnnpack {
        // V6 runs every page on the GPU; ColorUNet only tall pages, so it keeps the CPU tag
        _ if ready && i.user_gpu => 3,
        Some(Ok(())) if i.config.nnapi => 2,
        Some(Ok(())) => 1,
        _ => 0,
    };
    [state, i.stats.last_ms as i32, how]
}

fn color_stats() -> String {
    let i = info();
    let st = i.stats;
    let cover = if i.has_reference { tr!("・表紙参照あり", ", with cover reference", "・有封面参考") } else { String::new() };
    let busy = match i.busy {
        Some((w, h)) => tr!("（着色中 {w}×{h}）", " (coloring {w}×{h})", "（正在上色 {w}×{h}）"),
        None => String::new(),
    };
    let how = match (&i.xnnpack, i.config.xnnpack) {
        _ if i.user_gpu && matches!(i.load, Load::Ready { .. }) => "GPU".to_string(),
        (Some(Ok(())), _) => tr!("{}・{}スレッド", "{}, {} threads", "{}・{}线程", if i.config.nnapi { "NNAPI" } else { "XNNPACK" }, i.config.threads),
        _ => tr!("CPU・{}スレッド", "CPU, {} threads", "CPU・{}线程", i.config.threads),
    };
    let saved = if st.cached > 0 {
        tr!("・保存から{}枚（平均{:.2}秒）", ", {} from saved data (average {:.2} s)", "・来自保存{}页（平均{:.2}秒）", st.cached, st.cached_ms as f64 / 1000. / f64::from(st.cached))
    } else {
        String::new()
    };
    if st.count == 0 && st.cached == 0 {
        return match i.load {
            Load::Ready { .. } => tr!("AI着色: 待機中{cover}・{how}{busy}", "AI coloring: idle{cover}, {how}{busy}", "AI上色: 待机中{cover}・{how}{busy}"),
            Load::Failed => tr!("AI着色: {}", "AI coloring: {}", "AI上色: {}", lang::load_error(i.load_error.as_deref().unwrap_or_default(), MISSING)),
            Load::Loading => tr!("AI着色: モデル読み込み中", "AI coloring: loading the model", "AI上色: 正在加载模型"),
            Load::NotLoaded | Load::NoFolder => tr!("AI着色: モデル準備中", "AI coloring: preparing the models", "AI上色: 正在准备模型"),
        };
    }
    let last = if st.last_cached {
        tr!("AI着色 {:.2}秒（{}×{}、保存から）", "AI coloring {:.2} s ({}×{}, from saved data)", "AI上色 {:.2}秒（{}×{}、来自保存）", st.last_ms as f64 / 1000., st.last_w, st.last_h)
    } else {
        tr!(
            "AI着色 {:.1}秒（{}×{}、推論{:.1}秒）", "AI coloring {:.1} s ({}×{}, model {:.1} s)", "AI上色 {:.1}秒（{}×{}、推理{:.1}秒）",
            st.last_ms as f64 / 1000.,
            st.last_w,
            st.last_h,
            st.last.run_ms as f64 / 1000.
        )
    };
    let avg = if st.count > 0 {
        tr!(" 平均 {:.1}秒/{}枚", ", average {:.1} s over {} pages", " 平均 {:.1}秒/{}页", st.sum_ms as f64 / 1000. / f64::from(st.count), st.count)
    } else {
        String::new()
    };
    tr!("{last}{avg}{saved}{cover}・{how}{busy}", "{last}{avg}{saved}{cover}, {how}{busy}", "{last}{avg}{saved}{cover}・{how}{busy}")
}

// ---------------------------------------------------------------- C ABI

unsafe fn rgba_slice<'a>(px: *mut u8, w: i32, h: i32, stride: i32) -> Option<(&'a mut [u8], usize, usize, usize)> {
    if px.is_null() || w <= 0 || h <= 0 || stride < w * 4 {
        return None;
    }
    let (w, h, stride) = (w as usize, h as usize, stride as usize);
    let len = stride * (h - 1) + w * 4;
    Some((std::slice::from_raw_parts_mut(px, len), w, h, stride))
}

/// Without a cancel flag (tests, Bitmap entry point).
/// # Safety
/// `px` must point to at least `stride * (h - 1) + w * 4` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn ccm_colorize_rgba(px: *mut u8, w: i32, h: i32, stride: i32) -> i32 {
    ccm_colorize_rgba2(px, w, h, stride, std::ptr::null(), -1)
}

/// Called from ImageColorize.cpp. `px` is RGBA8888 (R in the lowest byte), `stride` in bytes.
/// `cancel` points at the viewer's cancel flag (gCancel[index]) and `tag` is that index.
/// # Safety
/// `px` must point to at least `stride * (h - 1) + w * 4` writable bytes, and `cancel` must be
/// null or valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn ccm_colorize_rgba2(px: *mut u8, w: i32, h: i32, stride: i32, cancel: *const i32, tag: i32) -> i32 {
    let Some((buf, w, h, stride)) = rgba_slice(px, w, h, stride) else {
        return RESULT_ERROR;
    };
    let cancel = Cancel::new(cancel, tag);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| colorize_rgba(buf, w, h, stride, cancel)))
        .unwrap_or(RESULT_ERROR)
}

/// Called from ImageColorize.cpp with the gray page (scaled for the screen) just before it is
/// colorized: keeps its luminance and queues the light-motion analysis. Returns at once.
/// # Safety
/// `px` must point to at least `stride * (h - 1) + w * 4` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ccm_motion_submit(px: *mut u8, w: i32, h: i32, stride: i32, page: i32, half: i32) {
    let Some((buf, w, h, stride)) = rgba_slice(px, w, h, stride) else {
        return;
    };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| motion::submit(buf, w, h, stride, page, half)));
}

/// Called from ImageCancel (ComittoNxX) when the viewer cancels its image work.
#[no_mangle]
pub extern "C" fn ccm_cancel(tag: i32) -> i32 {
    cancel(tag) as i32
}

/// Lets the native viewer code add a line to the in-app log (and logcat).
/// # Safety
/// `msg` must be null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ccm_log(prio: i32, msg: *const std::ffi::c_char) {
    if !msg.is_null() {
        log(prio, &std::ffi::CStr::from_ptr(msg).to_string_lossy());
    }
}

// ---------------------------------------------------------------- JNI

mod jni_api {
    use super::*;
    use jni::objects::{JClass, JObject, JString};
    use jni::sys::{jboolean, jint, jstring};
    use jni::JNIEnv;

    fn to_jstring(env: &mut JNIEnv, s: &str) -> jstring {
        env.new_string(s).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetModelDir(
        mut env: JNIEnv,
        _class: JClass,
        dir: JString,
        threads: jint,
    ) {
        let dir: Option<PathBuf> = if dir.is_null() {
            None
        } else {
            env.get_string(&dir).ok().map(|s| PathBuf::from(String::from(s)))
        };
        set_model_dir(dir, threads);
    }

    /// The user's own colorizer file ("" or null: the bundled one).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetUserModel(mut env: JNIEnv, _class: JClass, path: JString) {
        let path: Option<PathBuf> = if path.is_null() {
            None
        } else {
            env.get_string(&path).ok().map(String::from).filter(|s| !s.is_empty()).map(PathBuf::from)
        };
        let _ = std::panic::catch_unwind(move || set_user_model(path));
    }

    /// Models were downloaded: try a failed load again.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeRetryLoad(_env: JNIEnv, _class: JClass) {
        let _ = std::panic::catch_unwind(retry_load);
    }

    /// "v6" / "colorunet", or "!" and the reason the file cannot be used.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeProbeModel(mut env: JNIEnv, _class: JClass, path: JString) -> jstring {
        let path: String = env.get_string(&path).map(String::from).unwrap_or_default();
        let r = std::panic::catch_unwind(|| probe_model(Path::new(&path))).unwrap_or_else(|_| Err(tr!("読み込み中に止まりました", "Stopped while loading", "加载时中断")));
        let s = match r {
            Ok(k) => k.to_string(),
            Err(e) => format!("!{e}"),
        };
        to_jstring(&mut env, &s)
    }

    /// The user's V6 → its GPU file, from the template in the APK. "ok:<note>" or "!<reason>".
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeV6MakeGpu(
        mut env: JNIEnv,
        _class: JClass,
        onnx: JString,
        template: JString,
        out: JString,
    ) -> jstring {
        let onnx: String = env.get_string(&onnx).map(String::from).unwrap_or_default();
        let template: String = env.get_string(&template).map(String::from).unwrap_or_default();
        let out: String = env.get_string(&out).map(String::from).unwrap_or_default();
        crate::crash::stage("V6 を GPU 用に変換");
        let r = std::panic::catch_unwind(|| crate::v6conv::make_gpu_model(Path::new(&onnx), Path::new(&template), Path::new(&out)))
            .unwrap_or_else(|_| Err(tr!("変換中に止まりました", "Stopped while converting", "转换时中断")));
        let s = match r {
            Ok(note) => {
                crate::log(crate::LOG_INFO, &note);
                format!("ok:{note}")
            }
            Err(e) => {
                crate::log(crate::LOG_WARN, &tr!("V6 を GPU 用に変換できませんでした: {e}", "Could not convert V6 for the GPU: {e}", "无法将 V6 转换为 GPU 用: {e}"));
                format!("!{e}")
            }
        };
        to_jstring(&mut env, &s)
    }

    /// 0..=1000 while nativeV6MakeGpu runs.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeV6Progress(_env: JNIEnv, _class: JClass) -> jint {
        crate::v6conv::PROGRESS.load(std::sync::atomic::Ordering::Relaxed) as jint
    }

    /// Hands over CcmLiteRt.class so Rust threads can call LiteRT (Java).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeInitLiteRt(mut env: JNIEnv, _class: JClass, lite: JClass) {
        crate::litert::init(&mut env, &lite);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeStatus(
        mut env: JNIEnv,
        _class: JClass,
    ) -> jstring {
        let s = status();
        to_jstring(&mut env, &s)
    }

    /// Loads the model. Called on a background thread.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativePreload(_env: JNIEnv, _class: JClass) {
        let _ = std::panic::catch_unwind(preload);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeLastError(
        mut env: JNIEnv,
        _class: JClass,
    ) -> jstring {
        let s = last_error();
        to_jstring(&mut env, &s)
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeRecentLog(
        mut env: JNIEnv,
        _class: JClass,
    ) -> jstring {
        let s = recent_log();
        to_jstring(&mut env, &s)
    }

    /// Adds a line from the Java side (page turns, the UI watchdog) to logcat and the in-app log.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeLog(
        mut env: JNIEnv,
        _class: JClass,
        prio: jint,
        msg: JString,
    ) {
        if msg.is_null() {
            return;
        }
        if let Ok(m) = env.get_string(&msg) {
            log(prio, &String::from(m));
        }
    }

    /// Language of the phone ("ja"), for the texts that reach the screen.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetLang(mut env: JNIEnv, _class: JClass, code: JString) {
        if let Ok(c) = env.get_string(&code) {
            crate::lang::set(&String::from(c));
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeVersion(
        mut env: JNIEnv,
        _class: JClass,
    ) -> jstring {
        to_jstring(&mut env, env!("CARGO_PKG_VERSION"))
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeStats(
        mut env: JNIEnv,
        _class: JClass,
    ) -> jstring {
        let s = stats();
        to_jstring(&mut env, &s)
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetSizes(
        _env: JNIEnv,
        _class: JClass,
        guided: jint,
        small: jint,
    ) {
        set_sizes(guided.max(1) as usize, small.max(1) as usize);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetRunConfig(
        _env: JNIEnv,
        _class: JClass,
        threads: jint,
        accel: jint,
        spin: jboolean,
    ) {
        // accel: 0 CPU, 1 XNNPACK, 2 NNAPI; +4 GPU (LiteRT) for the pages that fit it
        let a = accel & 3;
        // +8 / +16: the GPU precision the colorizer's trial picked
        colorunet::GPU_PRECISION.store((accel >> 3) & 3, std::sync::atomic::Ordering::Relaxed);
        set_run_config(RunConfig { threads, xnnpack: a != 0, nnapi: a == 2, spin: spin != 0, gpu: accel & 4 != 0 });
    }

    /// `dir`: folder of the disk cache (null turns it off); `limit_mb` 0 stops new entries.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetCache(
        mut env: JNIEnv,
        _class: JClass,
        dir: JString,
        limit_mb: jint,
    ) {
        let dir = if dir.is_null() {
            None
        } else {
            env.get_string(&dir).ok().map(|s| PathBuf::from(String::from(s)))
        };
        set_cache(dir, limit_mb.max(0) as u64);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeClearCache(_env: JNIEnv, _class: JClass) {
        clear_cache();
    }

    /// `reference`: the book's cover-features file, or null for everything.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeClearSaved(
        mut env: JNIEnv,
        _class: JClass,
        reference: JString,
        color_dir: JString,
        motion_dir: JString,
        color: jboolean,
        motion: jboolean,
    ) -> jint {
        let mut text = |s: &JString| -> Option<PathBuf> {
            if s.is_null() {
                None
            } else {
                env.get_string(s).ok().map(|s| PathBuf::from(String::from(s)))
            }
        };
        let reference = text(&reference);
        let (Some(cd), Some(md)) = (text(&color_dir), text(&motion_dir)) else { return 0 };
        clear_saved(reference.as_deref(), &cd, &md, color != 0, motion != 0) as jint
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetRedo(_env: JNIEnv, _class: JClass, on: jboolean) {
        set_redo(on != 0);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeRedoMotionPage(_env: JNIEnv, _class: JClass, page: jint) {
        redo_motion_page(page);
    }

    /// Trial process: later steps and a crash are appended to `path` (the trial's .try file).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeTrialBegin(mut env: JNIEnv, _class: JClass, path: JString) {
        let path: String = env.get_string(&path).map(String::from).unwrap_or_default();
        crate::crash::begin(&path);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeTrialEnd(_env: JNIEnv, _class: JClass) {
        crate::crash::end();
    }

    /// Pages waiting for motion analysis (-1 when motion is off).
    /// Colour gauge (3 numbers) then motion gauge (5 numbers); see color_gauge and motion::gauge.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeGauge<'l>(
        env: JNIEnv<'l>,
        _class: JClass,
    ) -> jni::sys::jintArray {
        let c = color_gauge();
        let m = motion::gauge();
        let all: Vec<i32> = c.iter().chain(m.iter()).copied().collect();
        match env.new_int_array(all.len() as i32) {
            Ok(a) => {
                let _ = env.set_int_array_region(&a, 0, &all);
                a.into_raw()
            }
            Err(_) => std::ptr::null_mut(),
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeMotionPending(_env: JNIEnv, _class: JClass) -> jint {
        motion::pending()
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetPaused(_env: JNIEnv, _class: JClass, on: jboolean) {
        motion::set_paused(on != 0);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeBusy(_env: JNIEnv, _class: JClass) -> jboolean {
        (colorize_busy() || motion::working()) as jboolean
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeCacheUsedMb(_env: JNIEnv, _class: JClass) -> jint {
        (cache_used() / 1024 / 1024) as jint
    }

    /// `path`: the file that keeps this book's cover features, or null when no book is open.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetBook(
        mut env: JNIEnv,
        _class: JClass,
        path: JString,
    ) {
        let path: Option<PathBuf> = if path.is_null() {
            None
        } else {
            env.get_string(&path).ok().map(|s| PathBuf::from(String::from(s)))
        };
        set_book(path);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeHasReference(
        _env: JNIEnv,
        _class: JClass,
    ) -> jboolean {
        has_reference() as jboolean
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeTakeReferenceChanged(
        _env: JNIEnv,
        _class: JClass,
    ) -> jboolean {
        take_reference_changed() as jboolean
    }

    /// Offers an ARGB_8888 Bitmap (the cover) as the book's color reference. Returns 1 if learned.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeLearnReference(
        env: JNIEnv,
        _class: JClass,
        bitmap: JObject,
    ) -> jint {
        #[cfg(target_os = "android")]
        {
            bitmap::with_pixels(&env, &bitmap, |px, w, h, stride| {
                let len = stride * (h - 1) + w * 4;
                let buf = unsafe { std::slice::from_raw_parts(px, len) };
                std::panic::catch_unwind(|| learn_reference(buf, w, h, stride) as i32).unwrap_or(RESULT_ERROR)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (env, bitmap);
            RESULT_ERROR
        }
    }

    /// The colors of the book `ref_file` belongs to follow this ARGB_8888 Bitmap. PICK_* or -1.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativePickReference(
        mut env: JNIEnv,
        _class: JClass,
        ref_file: JString,
        bitmap: JObject,
    ) -> jint {
        let Ok(book) = env.get_string(&ref_file).map(|s| PathBuf::from(String::from(s))) else {
            return RESULT_ERROR;
        };
        #[cfg(target_os = "android")]
        {
            bitmap::with_pixels(&env, &bitmap, |px, w, h, stride| {
                let len = stride * (h - 1) + w * 4;
                let buf = unsafe { std::slice::from_raw_parts(px, len) };
                std::panic::catch_unwind(|| pick_reference(&book, buf, w, h, stride)).unwrap_or(RESULT_ERROR)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (book, bitmap);
            RESULT_ERROR
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeUnpickReference(
        mut env: JNIEnv,
        _class: JClass,
        ref_file: JString,
    ) -> jboolean {
        env.get_string(&ref_file).is_ok_and(|s| unpick_reference(&PathBuf::from(String::from(s)))) as jboolean
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeHasPicked(_env: JNIEnv, _class: JClass) -> jboolean {
        has_picked() as jboolean
    }

    /// mode: 0 off, 1 stage 1 (LBP), 2 stage 2 640, 3 stage 2 1280.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeMotionConfig(
        mut env: JNIEnv,
        _class: JClass,
        mode: jint,
        threads: jint,
        xnnpack: jint,
        dir: JString,
    ) {
        let dir: Option<PathBuf> = if dir.is_null() { None } else { env.get_string(&dir).ok().map(|s| PathBuf::from(String::from(s))) };
        motion::configure(motion::Mode::from_i32(mode), threads, (xnnpack & 63) as u8, dir);
    }

    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetColoring(_env: JNIEnv, _class: JClass, on: jboolean) {
        set_coloring(on != 0);
    }

    /// XNNPACK trial of one model ("color", "rt640", "rt1280", "tagger", "letters"), run in the
    /// app's separate trial process: "ok", "cpu: …" or "error: …" (a crash ends that process).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeXnnTrial(
        mut env: JNIEnv,
        _class: JClass,
        dir: JString,
        which: JString,
        threads: jint,
        guided: jint,
        small: jint,
    ) -> jstring {
        let dir: String = env.get_string(&dir).map(String::from).unwrap_or_default();
        let which: String = env.get_string(&which).map(String::from).unwrap_or_default();
        let dir = PathBuf::from(dir);
        // "diag:<method>:<which>": one line of the GPU診断 (times of load and three runs).
        if let Some(rest) = which.strip_prefix("diag:") {
            let (method, w) = rest.split_once(':').unwrap_or(("cpu", rest));
            crate::crash::stage(&format!("診断 {w} {method}"));
            let answer = if w == "color" {
                diag_color(&dir, method, threads, guided.max(0) as usize, small.max(0) as usize)
            } else {
                motion::diag(&dir, w, method, threads)
            };
            return to_jstring(&mut env, &answer);
        }
        // "gpu:rt640" / "gpu:color" try the LiteRT GPU.
        // "gpuacc:color" (GPU check): every precision, each opened twice, as a report line.
        if which == "gpuacc:color" {
            crate::crash::stage("GPU診断 着色の答え合わせ");
            return to_jstring(&mut env, &gpu_trial_color(&dir, threads, true));
        }
        // "gpu:v6:<path>": the user's own V6 and its -gpu.tfl next to it.
        if let Some(path) = which.strip_prefix("gpu:v6:") {
            crate::crash::stage("試し GPU 自分のV6");
            return to_jstring(&mut env, &gpu_trial_v6(Path::new(path), threads, false));
        }
        // "gpuacc:v6:<path>" (GPU診断): both precisions, every result
        if let Some(path) = which.strip_prefix("gpuacc:v6:") {
            crate::crash::stage("GPU診断 自分のV6の答え合わせ");
            return to_jstring(&mut env, &gpu_trial_v6(Path::new(path), threads, true));
        }
        if let Some(w) = which.strip_prefix("gpu:") {
            crate::crash::stage(&format!("試し GPU {w}"));
            let answer = if w == "color" { gpu_trial_color(&dir, threads, false) } else { motion::gpu_trial(&dir, w, threads) };
            return to_jstring(&mut env, &answer);
        }
        // "nnapi:rt640" tries NNAPI instead of XNNPACK.
        let (nnapi, which) = match which.strip_prefix("nnapi:") {
            Some(w) => (true, w.to_string()),
            None => (false, which),
        };
        crate::crash::stage(&format!("試し {} {}", if nnapi { "NNAPI" } else { "XNNPACK" }, which));
        let answer = if which == "color" {
            xnn_trial_color(&dir, threads, guided.max(0) as usize, small.max(0) as usize, nnapi)
        } else {
            motion::xnn_trial(&dir, &which, threads, nnapi)
        };
        to_jstring(&mut env, &answer)
    }

    /// GIF saving: start a recording.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeGifBegin(_env: JNIEnv, _class: JClass) {
        crate::gif_record::begin();
    }

    /// GIF saving: drop the recording.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeGifCancel(_env: JNIEnv, _class: JClass) {
        crate::gif_record::cancel();
    }

    /// GIF saving: adds the page area of the frame just drawn. Frames so far, or -1 (stop).
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeGifAdd(
        env: JNIEnv,
        _class: JClass,
        bitmap: JObject,
        x: jint,
        y: jint,
        w: jint,
        h: jint,
        rotated: jboolean,
        t_ms: jni::sys::jlong,
    ) -> jint {
        #[cfg(target_os = "android")]
        {
            bitmap::with_pixels(&env, &bitmap, |px, bw, bh, stride| {
                let len = stride * (bh - 1) + bw * 4;
                let buf = unsafe { std::slice::from_raw_parts(px as *const u8, len) };
                std::panic::catch_unwind(|| crate::gif_record::add(buf, bw, bh, stride, x, y, w, h, rotated != 0, t_ms)).unwrap_or(-1)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (env, bitmap, x, y, w, h, rotated, t_ms);
            -1
        }
    }

    /// GIF saving: writes the GIF to `path`. "" when saved, "still" when nothing moved (no
    /// file), otherwise why it failed.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeGifFinish(mut env: JNIEnv, _class: JClass, path: JString) -> jstring {
        let p: Option<PathBuf> = env.get_string(&path).ok().map(|s| PathBuf::from(String::from(s)));
        let msg = match p {
            None => tr!("保存先がありません", "There is nowhere to save", "没有保存位置"),
            Some(p) => match std::panic::catch_unwind(|| crate::gif_record::finish(&p)) {
                Ok(Ok(true)) => String::new(),
                Ok(Ok(false)) => "still".to_string(),
                Ok(Err(e)) => e,
                Err(_) => tr!("GIFを作れませんでした", "Could not make the GIF", "无法生成GIF"),
            },
        };
        to_jstring(&mut env, &msg)
    }

    /// Where ccm-diag.txt is (files/ccm-diag.txt).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeSetDiagPath(mut env: JNIEnv, _class: JClass, path: JString) {
        let p: Option<PathBuf> = if path.is_null() { None } else { env.get_string(&path).ok().map(|s| PathBuf::from(String::from(s))) };
        *diag_path().lock().unwrap_or_else(|e| e.into_inner()) = p;
    }

    /// The reader's motion options ("x=1;sfx=1;h=a1;sh=a1;hp=a1;fs=30;…", see motion::Opts).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeMotionOptions(mut env: JNIEnv, _class: JClass, spec: JString) {
        let spec: String = if spec.is_null() { String::new() } else { env.get_string(&spec).map(String::from).unwrap_or_default() };
        motion::set_options(&spec);
    }

    /// The viewer turns pages 90° clockwise (pseland) from now on.
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeMotionRotated(_env: JNIEnv, _class: JClass, on: jboolean) {
        motion::set_rotated(on != 0);
    }

    /// Warps the just-drawn page in the screen bitmap. See motion::draw for the result codes.
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeMotionDraw(
        env: JNIEnv,
        _class: JClass,
        bitmap: JObject,
        page: jint,
        half: jint,
        dl: jint,
        dt: jint,
        w: jint,
        h: jint,
        rotated: jboolean,
        t_ms: jni::sys::jlong,
        reuse: jboolean,
    ) -> jint {
        if w <= 0 || h <= 0 {
            return motion::DRAW_NONE;
        }
        #[cfg(target_os = "android")]
        {
            bitmap::with_pixels(&env, &bitmap, |px, bw, bh, stride| {
                let len = stride * (bh - 1) + bw * 4;
                let buf = unsafe { std::slice::from_raw_parts_mut(px, len) };
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    motion::draw_frame(buf, bw, bh, stride, page, half, dl, dt, w as usize, h as usize, rotated != 0, t_ms, reuse != 0)
                }))
                .unwrap_or(RESULT_ERROR)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (env, bitmap, page, half, dl, dt, rotated, t_ms, reuse);
            RESULT_ERROR
        }
    }

    /// Colorizes an ARGB_8888 android.graphics.Bitmap in place (memory order R,G,B,A).
    #[no_mangle]
    pub extern "system" fn Java_src_comitton_jni_CallCcmLibrary_nativeColorizeBitmap(
        env: JNIEnv,
        _class: JClass,
        bitmap: JObject,
    ) -> jint {
        #[cfg(target_os = "android")]
        {
            bitmap::with_pixels(&env, &bitmap, |px, w, h, stride| unsafe {
                ccm_colorize_rgba(px, w as i32, h as i32, stride as i32)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (env, bitmap);
            RESULT_ERROR
        }
    }

    #[cfg(target_os = "android")]
    mod bitmap {
        use super::super::*;
        use jni::objects::JObject;
        use jni::JNIEnv;
        use std::ffi::c_void;

        #[repr(C)]
        #[derive(Default)]
        struct AndroidBitmapInfo {
            width: u32,
            height: u32,
            stride: u32,
            format: i32,
            flags: u32,
        }
        const ANDROID_BITMAP_FORMAT_RGBA_8888: i32 = 1;

        #[link(name = "jnigraphics")]
        extern "C" {
            fn AndroidBitmap_getInfo(env: *mut jni::sys::JNIEnv, bmp: jni::sys::jobject, info: *mut AndroidBitmapInfo) -> i32;
            fn AndroidBitmap_lockPixels(env: *mut jni::sys::JNIEnv, bmp: jni::sys::jobject, addr: *mut *mut c_void) -> i32;
            fn AndroidBitmap_unlockPixels(env: *mut jni::sys::JNIEnv, bmp: jni::sys::jobject) -> i32;
        }

        /// Runs `f(pixels, width, height, stride)` on a locked RGBA_8888 bitmap.
        pub fn with_pixels(env: &JNIEnv, bitmap: &JObject, f: impl FnOnce(*mut u8, usize, usize, usize) -> i32) -> i32 {
            let raw_env = env.get_raw();
            let bmp = bitmap.as_raw();
            unsafe {
                let mut info = AndroidBitmapInfo::default();
                if AndroidBitmap_getInfo(raw_env, bmp, &mut info) != 0 || info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 {
                    return RESULT_ERROR;
                }
                let mut addr = std::ptr::null_mut();
                if AndroidBitmap_lockPixels(raw_env, bmp, &mut addr) != 0 || addr.is_null() {
                    return RESULT_ERROR;
                }
                let r = if info.width == 0 || info.height == 0 {
                    RESULT_ERROR
                } else {
                    f(addr.cast(), info.width as usize, info.height as usize, info.stride as usize)
                };
                AndroidBitmap_unlockPixels(raw_env, bmp);
                r
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn clear_saved_of_one_book() {
        let _one = serial();
        let root = std::env::temp_dir().join(format!("ccm-clear-{}", std::process::id()));
        let (cd, md, refs) = (root.join("c"), root.join("m"), root.join("refs"));
        for d in [&cd, &md, &refs] {
            std::fs::create_dir_all(d).unwrap();
        }
        let book_a = refs.join("a.bin");
        let book_b = refs.join("b.bin");
        super::open_book_keys(Some(super::keys_path(&book_a)));
        super::note_key(b'c', 1);
        super::note_key(b'm', 2);
        super::note_key(b'c', 1);
        super::open_book_keys(Some(super::keys_path(&book_b)));
        super::note_key(b'c', 3);
        for (d, f) in [(&cd, "0000000000000001.ccmc"), (&md, "0000000000000002.txt"), (&cd, "0000000000000003.ccmc")] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert_eq!(std::fs::read_to_string(super::keys_path(&book_a)).unwrap().lines().count(), 2);
        // colors of book A only: its motion and book B stay
        assert_eq!(super::clear_saved(Some(&book_a), &cd, &md, true, false), 1);
        assert!(!cd.join("0000000000000001.ccmc").exists());
        assert!(md.join("0000000000000002.txt").exists());
        assert!(cd.join("0000000000000003.ccmc").exists());
        assert_eq!(super::clear_saved(Some(&book_a), &cd, &md, false, true), 1);
        assert!(!super::keys_path(&book_a).exists());
        // everything
        assert_eq!(super::clear_saved(None, &cd, &md, true, true), 1);
        assert!(!cd.join("0000000000000003.ccmc").exists());
        super::open_book_keys(None);
        let _ = std::fs::remove_dir_all(&root);
    }

    use super::*;

    /// Host run of the GPU診断 lines on the CPU (needs CCM_MODEL_DIR and libonnxruntime.so on the path).
    #[test]
    #[ignore]
    fn diag_lines_on_host() {
        let Ok(dir) = std::env::var("CCM_MODEL_DIR") else { return };
        let dir = PathBuf::from(dir);
        println!("color cpu: {}", diag_color(&dir, "cpu", 4, 1152, 768));
        println!("color xnnpack: {}", diag_color(&dir, "xnnpack", 4, 1152, 768));
        for w in ["rt640", "rt1280", "tagger", "letters"] {
            println!("{w} cpu: {}", motion::diag(&dir, w, "cpu", 4));
        }
        println!("rt640 xnnpack: {}", motion::diag(&dir, "rt640", "xnnpack", 4));
        println!("tfl: {}", motion::diag(&dir, "tfl:op-add.tflite", "gpu", 4));
    }

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn a_chosen_page_wins_over_the_cover_until_it_is_given_back() {
        let _one = serial();
        let refs = std::env::temp_dir().join(format!("ccm-pick-{}", std::process::id()));
        std::fs::create_dir_all(&refs).unwrap();
        let (book, other) = (refs.join("a.bin"), refs.join("b.bin"));
        let of = |v: f32| Reference { tokens: vec![v; 64 * 256], brake: v };
        let used = || lock().reference.as_ref().map(|r| r.brake);
        save_reference(&book, &of(1.)).unwrap();
        set_book(Some(book.clone()));
        assert_eq!((used(), has_picked()), (Some(1.), false));
        save_reference(&picked_path(&book), &of(2.)).unwrap();
        set_book(Some(book.clone()));
        assert_eq!((used(), has_picked()), (Some(2.), true));
        assert!(!unpick_reference(&other), "another book is open");
        assert!(unpick_reference(&book));
        assert_eq!((used(), has_picked()), (Some(1.), false));
        assert!(!picked_path(&book).exists());

        // Pages: 200 x 300, gray or in strong colors that differ from tile to tile.
        let page = |w: usize, color: &dyn Fn(usize) -> bool| -> Vec<u8> {
            (0..w * 300)
                .flat_map(|i| {
                    let (x, y) = (i % w, i / w);
                    let k = (x / 25 + y / 25) % 3;
                    if color(x) { [if k == 0 { 230 } else { 60 }, if k == 1 { 200 } else { 80 }, if k == 2 { 220 } else { 70 }, 255] } else { [if (x + y) % 9 == 0 { 20 } else { 240 }; 4] }
                })
                .collect()
        };
        let gray = page(200, &|_| false);
        let full = page(200, &|_| true);
        let spread = page(400, &|x| x >= 200);
        assert_eq!(color_part(&gray, 200, 300, 800), None);
        assert_eq!(color_part(&full, 200, 300, 800), Some((0, 200)));
        assert_eq!(color_part(&spread, 400, 300, 1600), Some((200, 200)), "the colored half");
        // No model here: nothing is chosen and nothing is written.
        set_user_model(None);
        set_model_dir(Some(PathBuf::from("/nonexistent")), 4);
        assert_eq!(pick_reference(&book, &gray, 200, 300, 800), PICK_NOT_COLOR);
        assert_eq!(pick_reference(&book, &full, 200, 300, 800), PICK_NO_MODEL);
        assert_eq!(pick_reference(&other, &full, 200, 300, 800), RESULT_ERROR);
        assert_eq!((used(), has_picked(), picked_path(&book).exists()), (Some(1.), false, false));
        set_book(None);
        set_model_dir(None, 4);
        let _ = std::fs::remove_dir_all(&refs);
    }

    // Tests share the global state, so they run as one sequence.
    #[test]
    fn state_flow() {
        let _one = serial();
        // No folder yet: not ready, page untouched.
        set_model_dir(None, 4);
        let (w, h) = (3, 2);
        let mut px = vec![200u8; w * h * 4];
        assert_eq!(colorize_rgba(&mut px, w, h, w * 4, Cancel::NONE), RESULT_NOT_READY);
        assert!(px.iter().all(|&b| b == 200));

        // Folder without a model (not downloaded yet): preload fails, the page stays gray and
        // the status says where to get the models.
        set_model_dir(Some(PathBuf::from("/nonexistent")), 4);
        assert_eq!(colorize_rgba(&mut px, w, h, w * 4, Cancel::NONE), RESULT_NOT_READY);
        preload();
        assert_eq!(colorize_rgba(&mut px, w, h, w * 4, Cancel::NONE), RESULT_SKIPPED);
        assert!(px.iter().all(|&b| b == 200), "page left gray");
        assert!(status().contains("着色モデルがまだありません"));

        // A user model that is gone: that load fails and the dummy tint shows the error.
        set_user_model(Some(PathBuf::from("/nonexistent/v6_generator.onnx")));
        preload();
        assert_eq!(colorize_rgba(&mut px, w, h, w * 4, Cancel::NONE), RESULT_DUMMY);
        assert!(px[0] > px[2], "dummy tint should be warm");
        assert_eq!(px[3], 200, "alpha kept");
        assert!(status().contains("自分のモデルが見つかりません"));
        set_user_model(None);
        assert!(last_error().contains("モデル読み込み失敗"));
        assert!(recent_log().contains("モデルフォルダ"));

        // While another thread holds the engine, colorizing gives up at once.
        let guard = lock();
        let start = Instant::now();
        let r = std::thread::spawn(move || {
            let mut px = vec![128u8; 16];
            colorize_rgba(&mut px, 2, 2, 8, Cancel::NONE)
        })
        .join()
        .unwrap();
        drop(guard);
        assert_eq!(r, RESULT_BUSY);
        assert!(start.elapsed().as_millis() < 500);

        // The UI-side calls never wait for the engine.
        let guard = lock();
        let t = std::thread::spawn(|| (stats(), status(), has_reference(), take_reference_changed()));
        let start = Instant::now();
        let _ = t.join().unwrap();
        drop(guard);
        assert!(start.elapsed().as_millis() < 500);

        // Book reference file.
        let dir = std::env::temp_dir().join(format!("ccm-ref-test-{}", std::process::id()));
        let path = dir.join("book.bin");
        let r = Reference { tokens: vec![0.5; 64 * 256], brake: 0.75 };
        save_reference(&path, &r).unwrap();
        set_book(Some(path.clone()));
        assert!(has_reference());
        set_book(None);
        assert!(!has_reference());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_bad_stride() {
        let mut px = vec![0u8; 8];
        assert_eq!(unsafe { ccm_colorize_rgba(px.as_mut_ptr(), 2, 1, 4) }, RESULT_ERROR);
    }

    #[test]
    fn cancel_flag_is_read() {
        let flag = 1i32;
        let c = unsafe { Cancel::new(&flag, 0) };
        assert!(c.is_set());
        assert!(!Cancel::NONE.is_set());
        assert!(!cancel(12345), "no run in progress");
    }
}
