//! ColorUNet-Manga-61M page colorizer (MIT model). Tensor I/O follows ComiColorMate
//! src/engine.rs, which follows the publisher's training/export/to_web.py.
//! The cover reference (ref-encoder) is optional: without it the null tokens are used. CPU only.
use crate::ort::{Api, Cancel, Owned, RunConfig};
use std::time::Instant;
use std::path::Path;

const REF_LEN: usize = 64 * 256;
const MAX_PIXELS: usize = 32_000_000;

/// Long side of the guided prediction and of the low-resolution branch. The model was trained
/// with the page at a long side of 768 (model card), and the desktop app uses 1152 / 768.
/// 512 was tried first on Android and visibly lost color, so the defaults follow the desktop.
/// `small` must stay a multiple of 32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub guided: usize,
    pub small: usize,
}
impl Default for Sizes {
    fn default() -> Self {
        Self { guided: 1152, small: 768 }
    }
}

/// Cover features from the ref encoder: 64x256 tokens and the "brake" value.
#[derive(Clone, Debug)]
pub struct Reference {
    pub tokens: Vec<f32>,
    pub brake: f32,
}
impl Reference {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(4 * (REF_LEN + 1));
        for v in self.tokens.iter().chain(std::iter::once(&self.brake)) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut v = read_floats(bytes, REF_LEN + 1)?;
        let brake = v.pop().unwrap_or(1.);
        Ok(Self { tokens: v, brake })
    }
}

/// Which page colorizer the engine runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// ComiColorMate's ColorUNet (gray, small, tokens, brake -> rgb).
    ColorUnet,
    /// Manga Light Colorizer V6 placed by the user (L_bw, sam_level0/1, wd14_embedding ->
    /// rgb_pred). Run like the Windows app v0.4.1: a `side` x `side` square (512, the training
    /// size) with the SAM features and the WD14 embedding as zeros.
    LightV6 { side: usize },
}

/// Input size of V6 (Windows v0.4.1 `V6Plan::current()`: 512 without SAM).
pub const V6_SIDE: usize = 512;

/// The user's own GPU version of V6, made by tools/v6_to_tflite.py from their V6 .onnx and put
/// next to it: `<name>-gpu.tfl` (input 1x512x512x1 in [-1, 1], output 1x512x512x3 = rgb_pred).
pub fn v6_gpu_path(model: &Path) -> std::path::PathBuf {
    let stem = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    model.with_file_name(format!("{stem}-gpu.tfl"))
}

fn open_v6_gpu(model: &Path, threads: i32) -> Result<crate::litert::LiteRtModel, String> {
    let path = v6_gpu_path(model);
    if !path.is_file() {
        return Err(tr!("{} がありません", "{} is missing", "缺少 {}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
    }
    if !crate::litert::available() {
        return Err("LiteRT is not set up".into());
    }
    let m = crate::litert::LiteRtModel::open_with(&path, true, threads, GPU_PRECISION.load(std::sync::atomic::Ordering::Relaxed))?;
    if !m.on_gpu() {
        return Err(tr!("全部はGPUで開けない: {}", "Cannot run entirely on the GPU: {}", "无法完全在GPU上运行: {}", crate::litert::last_gpu_error()));
    }
    Ok(m)
}

/// Tells which kind of colorizer a model is from its input names.
pub fn kind_of(inputs: &[String]) -> Result<Kind, String> {
    let has = |n: &str| inputs.iter().any(|i| i == n);
    if has("L_bw") && has("sam_level0") && has("sam_level1") && has("wd14_embedding") {
        Ok(Kind::LightV6 { side: V6_SIDE })
    } else if has("gray") && has("small") && has("tokens") && has("brake") {
        Ok(Kind::ColorUnet)
    } else {
        Err(tr!("使えない形のモデルです（入力: {}）", "This kind of model cannot be used (inputs: {})", "无法使用这种模型（输入: {}）", inputs.join(", ")))
    }
}

/// Opens a model only to tell its kind (for the "use your own model" setting).
pub fn probe(ort_lib: &str, model: &Path) -> Result<Kind, String> {
    let api = Api::load(ort_lib)?;
    let env = api.env()?;
    let cfg = RunConfig { threads: 1, xnnpack: false, nnapi: false, spin: false, gpu: false };
    let (session, _) = api.session(&env, model, &cfg)?;
    let names = api.input_names(&session)?;
    drop(session);
    kind_of(&names)
}

pub struct Engine {
    pub kind: Kind,
    // Fields drop in declaration order: session before env, and the library last (inside api).
    /// The CPU session. A V6 that runs on the GPU lets it go (it holds the weights a second
    /// time, a few hundred MB) and opens it again only if a page has to fall back to the CPU.
    session: std::sync::Mutex<Option<Owned>>,
    model_path: std::path::PathBuf,
    encoder: Option<Owned>,
    memory: Owned,
    #[allow(dead_code)] // kept alive for the session
    env: Owned,
    api: Api,
    null: Vec<f32>,
    pub sizes: Sizes,
    pub config: RunConfig,
    /// What happened to XNNPACK when it was asked for: Ok, or why it could not be used.
    pub xnnpack: Option<Result<(), String>>,
    /// The page colorizer on the GPU (LiteRT), for pages that fit `GPU_SIZES`.
    gpu: Option<std::sync::Mutex<crate::litert::LiteRtModel>>,
    /// What happened to the GPU when it was asked for: Ok, or why it could not be used.
    pub gpu_state: Option<Result<(), String>>,
    /// How long opening the GPU model took (ms), for the trial's report.
    pub gpu_load_ms: u128,
}

/// The GPU colorizer file and its fixed sizes: gray (h, w) and small (h, w). Pages up to
/// 3:4 (w:h) at the app's 1152 / 768 sizes fit; they are padded to these sizes.
pub const GPU_MODEL: &str = "colorunet-gpu.tfl";
pub const GPU_SIZES: (usize, usize, usize, usize) = (1152, 864, 768, 576);
// ORT sessions may be run from any thread; every call into Engine is serialised by a Mutex.
unsafe impl Send for Engine {}

impl Engine {
    /// `model` is the page colorizer .onnx; `null_tokens` is null-tokens.bin from the
    /// ComiColorMate model package (64x256 little-endian f32). `encoder` is the optional
    /// cover encoder (ref-encoder).
    pub fn load(
        ort_lib: &str,
        model: &Path,
        encoder: Option<&Path>,
        null_tokens: &Path,
        config: RunConfig,
    ) -> Result<Self, String> {
        let file = std::fs::read(null_tokens).map_err(|e| format!("{}: {e}", null_tokens.display()))?;
        let null = read_floats(&file, REF_LEN)?;
        let api = Api::load(ort_lib)?;
        let env = api.env()?;
        let memory = api.memory()?;
        // If the session cannot be made with XNNPACK (some builds or models refuse it), fall back
        // to the plain CPU session instead of failing.
        let (session, xnnpack) = match api.session(&env, model, &config) {
            Ok(v) => v,
            Err(e) if config.xnnpack => {
                let (s, _) = api.session(&env, model, &RunConfig { xnnpack: false, ..config })?;
                (s, Some(Err(e)))
            }
            Err(e) => return Err(e),
        };
        let gpu_t0 = Instant::now();
        let (gpu, gpu_state) = if config.gpu {
            match open_gpu(model, config.threads) {
                Ok(m) => (Some(std::sync::Mutex::new(m)), Some(Ok(()))),
                Err(e) => (None, Some(Err(e))),
            }
        } else {
            (None, None)
        };
        // The cover encoder runs once per book: plain CPU is enough.
        let encoder = match encoder {
            Some(p) => Some(api.session(&env, p, &RunConfig { xnnpack: false, ..config })?.0),
            None => None,
        };
        Ok(Self {
            kind: Kind::ColorUnet,
            session: std::sync::Mutex::new(Some(session)),
            model_path: model.to_path_buf(),
            encoder,
            memory,
            env,
            api,
            null,
            sizes: Sizes::default(),
            config,
            xnnpack,
            gpu,
            gpu_state,
            gpu_load_ms: gpu_t0.elapsed().as_millis(),
        })
    }

    /// A colorizer the user placed (see `probe`). Plain CPU (an unknown model could crash in
    /// XNNPACK, NNAPI or on the GPU), no cover encoder. A ColorUNet-type model uses the null
    /// tokens of the app's own package when they are there.
    pub fn load_user(ort_lib: &str, model: &Path, null_tokens: &Path, config: RunConfig) -> Result<Self, String> {
        let api = Api::load(ort_lib)?;
        let env = api.env()?;
        let memory = api.memory()?;
        let cfg = RunConfig { xnnpack: false, nnapi: false, gpu: false, ..config };
        let (session, _) = api.session(&env, model, &cfg)?;
        let kind = kind_of(&api.input_names(&session)?)?;
        // V6 on the GPU only from the user's own converted file, and only after the trial passed
        // (`config.gpu`); everything else stays on the plain CPU.
        let gpu_t0 = Instant::now();
        let (gpu, gpu_state) = match kind {
            Kind::LightV6 { .. } if config.gpu => match open_v6_gpu(model, config.threads) {
                Ok(m) => (Some(std::sync::Mutex::new(m)), Some(Ok(()))),
                Err(e) => (None, Some(Err(e))),
            },
            _ => (None, None),
        };
        let gpu_load_ms = gpu_t0.elapsed().as_millis();
        let null = match kind {
            Kind::ColorUnet => {
                let file = std::fs::read(null_tokens).map_err(|e| format!("{}: {e}", null_tokens.display()))?;
                read_floats(&file, REF_LEN)?
            }
            Kind::LightV6 { .. } => Vec::new(),
        };
        // V6 on the GPU: the CPU session is not needed (see `session`)
        let session = if gpu.is_some() {
            drop(session);
            None
        } else {
            Some(session)
        };
        Ok(Self {
            kind,
            session: std::sync::Mutex::new(session),
            model_path: model.to_path_buf(),
            encoder: None,
            memory,
            env,
            api,
            null,
            sizes: Sizes::default(),
            config: cfg,
            xnnpack: None,
            gpu,
            gpu_state,
            gpu_load_ms,
        })
    }

    /// Runs `f` with the CPU session, opening it again first when it was let go.
    fn with_session<R>(&self, f: impl FnOnce(&Owned) -> Result<R, String>) -> Result<R, String> {
        let mut g = self.session.lock().map_err(|_| "CPU session lock".to_string())?;
        if g.is_none() {
            crate::log(crate::LOG_INFO, "着色: GPUで塗れないページのため、CPUの着色を読み込む");
            *g = Some(self.api.session(&self.env, &self.model_path, &self.config)?.0);
        }
        f(g.as_ref().expect("session"))
    }

    /// True when the page colorizer is on the GPU.
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// Cover features for a color page (engine.rs `reference`): the page stretched to 256x256,
    /// RGB in [0,1], through the ref encoder.
    pub fn reference_rgba(&self, px: &[u8], w: usize, h: usize, stride: usize, cancel: Cancel) -> Result<Reference, String> {
        let encoder = self.encoder.as_ref().ok_or_else(|| tr!("表紙参照モデルがありません", "The cover reference model is missing", "缺少封面参考模型"))?;
        check_buffer(px, w, h, stride)?;
        let side = 256usize;
        let pixels = side * side;
        let mut image = vec![0f32; 3 * pixels];
        let xs = axis(w, side);
        let ys = axis(h, side);
        for y in 0..side {
            for x in 0..side {
                for c in 0..3 {
                    image[c * pixels + y * side + x] =
                        bilinear(xs[x], ys[y], |i, j| f32::from(px[j * stride + i * 4 + c]) / 255.);
                }
            }
        }
        let mut tokens = vec![0f32; REF_LEN];
        let mut brake = [0f32];
        self.api.run(
            encoder,
            &self.memory,
            &[(c"ref", &[1, 3, 256, 256], &image)],
            &mut [(c"tokens", &[1, 64, 256], &mut tokens), (c"brake", &[1], &mut brake)],
            cancel,
        )?;
        if tokens.iter().chain(&brake).any(|v| !v.is_finite()) {
            return Err("Model produced invalid cover features".into());
        }
        Ok(Reference { tokens, brake: brake[0] })
    }

    /// Runs the model on a page whose luminance is `source_gray` (w x h, 0..1).
    pub fn predict(
        &self,
        source_gray: &[f32],
        w: usize,
        h: usize,
        reference: Option<&Reference>,
        cancel: Cancel,
        timing: &mut Timing,
    ) -> Result<Prediction, String> {
        cancel.check()?;
        if let Kind::LightV6 { side } = self.kind {
            return self.predict_v6(source_gray, w, h, side, cancel, timing);
        }
        let start = Instant::now();
        let (gw, gh) = fit(w, h, self.sizes.guided, 1);
        let (sw, sh) = fit(w, h, self.sizes.small, 32);
        let gray = resize(source_gray, w, h, gw, gh);
        let small = resize(source_gray, w, h, sw, sh);
        let (tokens, brake) = match reference {
            Some(r) => (r.tokens.as_slice(), [r.brake]),
            None => (self.null.as_slice(), [1f32]),
        };
        timing.pre_ms += ms(start);
        if let Some(gpu) = &self.gpu {
            let (gh0, gw0, sh0, sw0) = GPU_SIZES;
            if self.sizes.guided == gh0 && self.sizes.small == sh0 && gw <= gw0 && gh <= gh0 && sw <= sw0 && sh <= sh0 {
                let start = Instant::now();
                let g = pad(&gray, gw, gh, gw0, gh0);
                let sm = pad(&small, sw, sh, sw0, sh0);
                let r = gpu
                    .lock()
                    .map_err(|_| "GPU model lock".to_string())
                    .and_then(|mut m| m.run_named(&[("gray", &g), ("small", &sm), ("tokens", tokens), ("brake", &brake)], &["rgb"]));
                match r {
                    Ok(out) if out.len() == 3 * gw0 * gh0 => {
                        let mut rgb = vec![0f32; 3 * gw * gh];
                        for c in 0..3 {
                            for y in 0..gh {
                                let src = &out[(c * gh0 + y) * gw0..][..gw];
                                rgb[(c * gh + y) * gw..][..gw].copy_from_slice(src);
                            }
                        }
                        timing.run_ms += ms(start);
                        if rgb.iter().any(|v| !v.is_finite()) {
                            return Err("Model produced invalid colors (GPU)".into());
                        }
                        return Ok(Prediction { w: gw, h: gh, rgb });
                    }
                    Ok(out) => crate::log(crate::LOG_WARN, &tr!("着色: GPUの答えの数が違う（{}）ので、このページはCPUで", "Coloring: the GPU returned a wrong amount of data ({}), so this page uses the CPU", "上色: GPU返回的数据量不对（{}），此页改用CPU", out.len())),
                    Err(e) => crate::log(crate::LOG_WARN, &tr!("着色: GPUで失敗したので、このページはCPUで: {e}", "Coloring: the GPU failed, so this page uses the CPU: {e}", "上色: GPU运行失败，此页改用CPU: {e}")),
                }
            }
        }
        let start = Instant::now();
        let mut rgb = vec![0f32; 3 * gw * gh];
        self.with_session(|session| self.api.run(
            session,
            &self.memory,
            &[
                (c"gray", &[1, 1, gh as i64, gw as i64], &gray),
                (c"small", &[1, 1, sh as i64, sw as i64], &small),
                (c"tokens", &[1, 64, 256], tokens),
                (c"brake", &[1], &brake),
            ],
            &mut [(c"rgb", &[1, 3, gh as i64, gw as i64], &mut rgb)],
            cancel,
        ))?;
        timing.run_ms += ms(start);
        if rgb.iter().any(|v| !v.is_finite()) {
            return Err("Model produced invalid colors".into());
        }
        Ok(Prediction { w: gw, h: gh, rgb })
    }

    /// Manga Light Colorizer V6, as the Windows app's `light_v6` (engine.rs, v0.4.1): the gray
    /// page stretched to a `side` square with a triangle filter, in [-1, 1]; SAM and WD14 as
    /// zeros; the answer's color offset (prediction minus the gray it was given) is kept.
    /// The Prediction holds `g + offset`, where g is the page shrunk the way `compose` shrinks
    /// it, so `compose` adds exactly that offset to the page's own luminance.
    fn predict_v6(
        &self,
        source_gray: &[f32],
        w: usize,
        h: usize,
        side: usize,
        cancel: Cancel,
        timing: &mut Timing,
    ) -> Result<Prediction, String> {
        let start = Instant::now();
        let unit = resize_triangle(source_gray, w, h, side, side);
        let input: Vec<f32> = unit.iter().map(|v| v * 2. - 1.).collect();
        let (s0, s1) = (side / 16, side / 32);
        let level0 = vec![0f32; 256 * s0 * s0];
        let level1 = vec![0f32; 256 * s1 * s1];
        let wd14 = [0f32; 1024];
        let plane = side * side;
        let mut pred = vec![0f32; 3 * plane];
        let (s0, s1, n) = (s0 as i64, s1 as i64, side as i64);
        timing.pre_ms += ms(start);
        let start = Instant::now();
        let mut done = false;
        if let Some(gpu) = &self.gpu {
            // The GPU file takes 1x512x512x1 (the same numbers as 1x1x512x512) and answers
            // 1x512x512x3 (pixel by pixel); turn it into planes. The one made on the device keeps
            // the SAM / WD14 inputs (zeros, so their order does not matter); an older hand-made
            // file has L_bw only.
            let run = |m: &mut crate::litert::LiteRtModel| {
                m.run_named(
                    &[("L_bw", &input), ("sam_level0", &level0), ("sam_level1", &level1), ("wd14_embedding", &wd14)],
                    &["rgb_pred"],
                )
                .or_else(|e| m.run(&input).map_err(|e2| format!("{e} / {e2}")))
            };
            match gpu.lock().map_err(|_| "GPU model lock".to_string()).and_then(|mut m| run(&mut m)) {
                Ok(out) if out.len() == 3 * plane => {
                    for i in 0..plane {
                        for c in 0..3 {
                            pred[c * plane + i] = out[i * 3 + c];
                        }
                    }
                    done = true;
                }
                Ok(out) => crate::log(crate::LOG_WARN, &tr!("着色: V6のGPUの答えの数が違う（{}）ので、このページはCPUで", "Coloring: V6 on the GPU returned a wrong amount of data ({}), so this page uses the CPU", "上色: V6在GPU上返回的数据量不对（{}），此页改用CPU", out.len())),
                Err(e) => crate::log(crate::LOG_WARN, &tr!("着色: V6をGPUで動かせなかったので、このページはCPUで: {e}", "Coloring: V6 could not run on the GPU, so this page uses the CPU: {e}", "上色: V6无法在GPU上运行，此页改用CPU: {e}")),
            }
        }
        if !done {
        self.with_session(|session| self.api.run(
            session,
            &self.memory,
            &[
                (c"L_bw", &[1, 1, n, n], &input),
                (c"sam_level0", &[1, 256, s0, s0], &level0),
                (c"sam_level1", &[1, 256, s1, s1], &level1),
                (c"wd14_embedding", &[1, 1024], &wd14),
            ],
            &mut [(c"rgb_pred", &[1, 3, n, n], &mut pred)],
            cancel,
        ))?;
        }
        timing.run_ms += ms(start);
        if pred.iter().any(|v| !v.is_finite()) {
            return Err(tr!("V6モデルが無効な色を返しました", "The V6 model returned invalid colors", "V6模型返回了无效的颜色"));
        }
        let start = Instant::now();
        let g = resize(source_gray, w, h, side, side);
        let mut rgb = vec![0f32; 3 * plane];
        for c in 0..3 {
            for i in 0..plane {
                rgb[c * plane + i] = g[i] + pred[c * plane + i] * 0.5 + 0.5 - unit[i];
            }
        }
        timing.pre_ms += ms(start);
        Ok(Prediction { w: side, h: side, rgb })
    }

    /// Colorizes an RGBA8888 buffer in place (alpha is kept). `stride` is in bytes.
    pub fn colorize_rgba(
        &self,
        px: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
        reference: Option<&Reference>,
        cancel: Cancel,
    ) -> Result<Timing, String> {
        check_buffer(px, w, h, stride)?;
        let mut timing = Timing::default();
        let start = Instant::now();
        let source_gray = luminance(px, w, h, stride);
        timing.pre_ms += ms(start);
        let prediction = self.predict(&source_gray, w, h, reference, cancel, &mut timing)?;
        let start = Instant::now();
        compose(px, w, h, stride, &source_gray, &prediction, self.config.threads, cancel)?;
        timing.post_ms += ms(start);
        Ok(timing)
    }
}

/// Opens the GPU colorizer next to `model`; only when the whole model is on the GPU.
/// GPU precision for the page colorizer (see `LiteRtModel::open_with`); the trial picks it.
pub static GPU_PRECISION: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

fn open_gpu(model: &Path, threads: i32) -> Result<crate::litert::LiteRtModel, String> {
    let path = model.with_file_name(GPU_MODEL);
    if !path.is_file() {
        return Err(tr!("{GPU_MODEL} がありません", "{GPU_MODEL} is missing", "缺少 {GPU_MODEL}"));
    }
    if !crate::litert::available() {
        return Err("LiteRT is not set up".into());
    }
    let m = crate::litert::LiteRtModel::open_with(&path, true, threads, GPU_PRECISION.load(std::sync::atomic::Ordering::Relaxed))?;
    if !m.on_gpu() {
        return Err(tr!("全部はGPUで開けない: {}", "Cannot run entirely on the GPU: {}", "无法完全在GPU上运行: {}", crate::litert::last_gpu_error()));
    }
    Ok(m)
}

/// Copies a w x h plane into a tw x th one (top left), repeating the last column and row.
fn pad(src: &[f32], w: usize, h: usize, tw: usize, th: usize) -> Vec<f32> {
    let mut out = vec![0f32; tw * th];
    for y in 0..th {
        let row = &src[y.min(h - 1) * w..][..w];
        let dst = &mut out[y * tw..][..tw];
        dst[..w].copy_from_slice(row);
        let last = row[w - 1];
        dst[w..].iter_mut().for_each(|v| *v = last);
    }
    out
}

/// Where the time of one page went, in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub pre_ms: u64,
    pub run_ms: u64,
    pub post_ms: u64,
}

fn ms(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

/// The model's colors for one page, at the size it was predicted at (planar RGB, 0..1).
#[derive(Clone, Debug)]
pub struct Prediction {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<f32>,
}

const CACHE_MAGIC: &[u8; 6] = b"CCMC1\0";

impl Prediction {
    /// Compact form for the on-disk cache: Y at full size and Cb/Cr at half size (8 bit each),
    /// about 1.5 bytes per predicted pixel. The colors are smooth, so halving the chroma is
    /// not visible; luminance keeps full size because the page's own lines come from it.
    pub fn to_bytes(&self) -> Vec<u8> {
        let (w, h) = (self.w, self.h);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let plane = w * h;
        let mut out = Vec::with_capacity(10 + plane + 2 * cw * ch);
        out.extend_from_slice(CACHE_MAGIC);
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        let px = |i: usize| (self.rgb[i], self.rgb[plane + i], self.rgb[2 * plane + i]);
        for i in 0..plane {
            let (r, g, b) = px(i);
            out.push(q(0.299 * r + 0.587 * g + 0.114 * b));
        }
        let mut cb = Vec::with_capacity(cw * ch);
        let mut cr = Vec::with_capacity(cw * ch);
        for cy in 0..ch {
            for cx in 0..cw {
                let (mut sb, mut sr, mut n) = (0f32, 0f32, 0f32);
                for y in (2 * cy)..(2 * cy + 2).min(h) {
                    for x in (2 * cx)..(2 * cx + 2).min(w) {
                        let (r, g, b) = px(y * w + x);
                        sb += -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                        sr += 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                        n += 1.;
                    }
                }
                cb.push(q(sb / n + 0.5));
                cr.push(q(sr / n + 0.5));
            }
        }
        out.extend_from_slice(&cb);
        out.extend_from_slice(&cr);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 10 || &bytes[..6] != CACHE_MAGIC {
            return Err("cache file is not a prediction".into());
        }
        let w = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let plane = w * h;
        if w == 0 || h == 0 || bytes.len() != 10 + plane + 2 * cw * ch {
            return Err("cache file has the wrong size".into());
        }
        let ys = &bytes[10..10 + plane];
        let cbs = &bytes[10 + plane..10 + plane + cw * ch];
        let crs = &bytes[10 + plane + cw * ch..];
        // Chroma back to full size with the same bilinear sampling as everywhere else.
        let cb = resize(&cbs.iter().map(|&v| f32::from(v) / 255. - 0.5).collect::<Vec<_>>(), cw, ch, w, h);
        let cr = resize(&crs.iter().map(|&v| f32::from(v) / 255. - 0.5).collect::<Vec<_>>(), cw, ch, w, h);
        let mut rgb = vec![0f32; 3 * plane];
        for i in 0..plane {
            let y = f32::from(ys[i]) / 255.;
            rgb[i] = y + 1.402 * cr[i];
            rgb[plane + i] = y - 0.344_136 * cb[i] - 0.714_136 * cr[i];
            rgb[2 * plane + i] = y + 1.772 * cb[i];
        }
        Ok(Self { w, h, rgb })
    }
}

fn q(v: f32) -> u8 {
    (v.clamp(0., 1.) * 255.).round() as u8
}

/// Rec. 709 luminance of an RGBA page, 0..1.
pub fn luminance(px: &[u8], w: usize, h: usize, stride: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        for p in px[y * stride..y * stride + w * 4].chunks_exact(4) {
            v.push((0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255.);
        }
    }
    v
}

/// Puts the predicted colors on the page: the page's own luminance plus the prediction's
/// difference from the gray it was given (engine.rs), upsampled. Rows are split over `threads`.
/// The result is built aside and copied in at the end, so a cancel leaves the page as it was.
#[allow(clippy::too_many_arguments)]
pub fn compose(
    px: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    source_gray: &[f32],
    p: &Prediction,
    threads: i32,
    cancel: Cancel,
) -> Result<(), String> {
    check_buffer(px, w, h, stride)?;
    let (gw, gh) = (p.w, p.h);
    let gray = resize(source_gray, w, h, gw, gh);
    let plane = gw * gh;
    let mut delta = p.rgb.clone();
    for c in 0..3 {
        for (d, g) in delta[c * plane..(c + 1) * plane].iter_mut().zip(&gray) {
            *d -= g;
        }
    }
    let xs = axis(gw, w);
    let ys = axis(gh, h);
    let mut out = vec![0u8; w * h * 3];
    let parts = (threads.clamp(1, 8) as usize).min(h);
    let rows_per = h.div_ceil(parts);
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for (part, chunk) in out.chunks_mut(rows_per * w * 3).enumerate() {
            let (xs, ys, delta, failed) = (&xs, &ys, &delta, &failed);
            scope.spawn(move || {
                let y0 = part * rows_per;
                for (r, row) in chunk.chunks_exact_mut(w * 3).enumerate() {
                    let y = y0 + r;
                    if r % 32 == 0 && (cancel.is_set() || failed.load(std::sync::atomic::Ordering::Relaxed)) {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    let sy = ys[y];
                    let (ra, rb) = (sy.a * gw, sy.b * gw);
                    for x in 0..w {
                        let sx = xs[x];
                        let l = source_gray[y * w + x];
                        for c in 0..3 {
                            let d = &delta[c * plane..];
                            let top = d[ra + sx.a] * (1. - sx.t) + d[ra + sx.b] * sx.t;
                            let bottom = d[rb + sx.a] * (1. - sx.t) + d[rb + sx.b] * sx.t;
                            let v = l + top * (1. - sy.t) + bottom * sy.t;
                            row[x * 3 + c] = (v.clamp(0., 1.) * 255.).round() as u8;
                        }
                    }
                }
            });
        }
    });
    cancel.check()?;
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(crate::ort::CANCELED.into());
    }
    for y in 0..h {
        let dst = &mut px[y * stride..y * stride + w * 4];
        for (d, s) in dst.chunks_exact_mut(4).zip(out[y * w * 3..(y + 1) * w * 3].chunks_exact(3)) {
            d[..3].copy_from_slice(s);
        }
    }
    Ok(())
}

fn check_buffer(px: &[u8], w: usize, h: usize, stride: usize) -> Result<usize, String> {
    let count = w.checked_mul(h).ok_or("Image dimensions overflow")?;
    if count == 0 || count > MAX_PIXELS || stride < w * 4 || px.len() < stride * (h - 1) + w * 4 {
        return Err("Invalid RGBA buffer".into());
    }
    Ok(count)
}

fn read_floats(bytes: &[u8], count: usize) -> Result<Vec<f32>, String> {
    if bytes.len() != count * 4 {
        return Err("token file size mismatch".into());
    }
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .collect();
    if v.iter().any(|f| !f.is_finite()) {
        return Err("token file contains invalid values".into());
    }
    Ok(v)
}
pub(crate) fn fit(w: usize, h: usize, long: usize, unit: usize) -> (usize, usize) {
    let scale = (long as f64 / (w.max(h) as f64)).min(1.);
    let dim = |n| ((n as f64 * scale / unit as f64).round() as usize).max(1) * unit;
    (dim(w), dim(h))
}
#[derive(Copy, Clone)]
struct Sample {
    a: usize,
    b: usize,
    t: f32,
}
fn axis(source: usize, target: usize) -> Vec<Sample> {
    (0..target)
        .map(|p| {
            let at = (((p as f64 + 0.5) * source as f64 / target as f64) - 0.5).clamp(0., (source - 1) as f64);
            let a = at as usize;
            Sample {
                a,
                b: (a + 1).min(source - 1),
                t: (at - a as f64) as f32,
            }
        })
        .collect()
}
#[inline]
fn bilinear(x: Sample, y: Sample, get: impl Fn(usize, usize) -> f32) -> f32 {
    let row = |j| get(x.a, j) * (1. - x.t) + get(x.b, j) * x.t;
    row(y.a) * (1. - y.t) + row(y.b) * y.t
}
pub(crate) fn resize(src: &[f32], w: usize, h: usize, new_w: usize, new_h: usize) -> Vec<f32> {
    if w == new_w && h == new_h {
        return src.to_vec();
    }
    let xs = axis(w, new_w);
    let ys = axis(h, new_h);
    let mut v = Vec::with_capacity(new_w * new_h);
    for &y in &ys {
        for &x in &xs {
            v.push(bilinear(x, y, |i, j| src[j * w + i]));
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fit_keeps_multiple_of_32() {
        let (w, h) = fit(1200, 1700, 512, 32);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w.max(h) <= 512 + 16);
    }
    #[test]
    fn reference_bytes_round_trip() {
        let r = Reference { tokens: (0..REF_LEN).map(|i| i as f32 * 0.5).collect(), brake: 0.25 };
        let back = Reference::from_bytes(&r.to_bytes()).unwrap();
        assert_eq!(back.tokens, r.tokens);
        assert_eq!(back.brake, 0.25);
        assert!(Reference::from_bytes(&[0u8; 12]).is_err());
    }
    #[test]
    fn resize_identity() {
        let v = vec![0.1, 0.2, 0.3, 0.4];
        assert_eq!(resize(&v, 2, 2, 2, 2), v);
    }
}

/// Shrinks (or stretches) a plane with a triangle (tent) filter whose width follows the scale,
/// like `image::imageops::resize(.., FilterType::Triangle)` that the Windows app uses for V6.
pub(crate) fn resize_triangle(src: &[f32], w: usize, h: usize, new_w: usize, new_h: usize) -> Vec<f32> {
    fn weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
        let ratio = src as f32 / dst as f32;
        let scale = ratio.max(1.);
        let support = scale; // triangle support 1.0, widened when shrinking
        (0..dst)
            .map(|x| {
                let center = (x as f32 + 0.5) * ratio;
                let left = ((center - support).floor().max(0.)) as usize;
                let right = ((center + support).ceil() as usize).min(src);
                let mut ws: Vec<f32> = (left..right)
                    .map(|i| (1. - ((i as f32 + 0.5 - center) / scale).abs()).max(0.))
                    .collect();
                let sum: f32 = ws.iter().sum();
                if sum > 0. {
                    ws.iter_mut().for_each(|v| *v /= sum);
                } else {
                    // Should not happen; take the nearest pixel.
                    ws = vec![0.; right - left];
                    let nearest = (center as usize).clamp(left, right - 1) - left;
                    ws[nearest] = 1.;
                }
                (left, ws)
            })
            .collect()
    }
    let xw = weights(w, new_w);
    let yw = weights(h, new_h);
    let mut across = vec![0f32; new_w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for (x, (left, ws)) in xw.iter().enumerate() {
            across[y * new_w + x] = ws.iter().enumerate().map(|(k, v)| row[left + k] * v).sum();
        }
    }
    let mut out = vec![0f32; new_w * new_h];
    for (y, (top, ws)) in yw.iter().enumerate() {
        for x in 0..new_w {
            out[y * new_w + x] = ws.iter().enumerate().map(|(k, v)| across[(top + k) * new_w + x] * v).sum();
        }
    }
    out
}
