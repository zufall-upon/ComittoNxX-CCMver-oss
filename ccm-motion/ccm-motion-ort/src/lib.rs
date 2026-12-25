//! Stage 2: RT-DETRv4-X Manga109-s, static INT8 (1280 px like the GPU pack,
//! or 640 px for speed; about 90 MB each), on the CPU.
//! The same pre/post-processing lives in ccm-motion-core::rtdetr; this crate
//! only owns the ONNX Runtime session, so Windows can swap in DirectML and
//! Android NNAPI/XNNPACK without touching the motion logic.
pub mod ort;

use ccm_motion_core::expression::{self, Scores, Tagger};
use ccm_motion_core::img::{Filter, Mask, Plane, Rgb};
use ccm_motion_core::sfx::{self, LetterDetector, Letters};
use ccm_motion_core::{frame::Luma, rtdetr, Detections, PeopleDetector};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
pub use ort::Device;


/// One model's session. A DirectML session that cannot be created, or that
/// fails while running, is opened again on the CPU and the reason is kept
/// in `fallback` for the log.
struct Net {
    // Fields drop in this order: the session before the environment, and the
    // library (api) last, so no release call runs into an unloaded DLL.
    session: ort::Owned,
    memory: ort::Owned,
    _env: ort::Owned,
    api: ort::Api,
    model: PathBuf,
    threads: i32,
    lean: bool,
    device: Device,
    _dims: Vec<(CString, i64)>,
    fallback: Option<String>,
}

impl Net {
    fn open(library: &str, model: &Path, threads: i32, lean: bool, device: Device, disable_fusion: bool,
            dims: &[(&CStr, i64)]) -> Result<Self, String> {
        let api = ort::Api::load(library)?;
        let env = api.env()?;
        let memory = api.memory()?;
        let mut fallback = None;
        let mut used = device;
        let session = match api.session_on(&env, model, threads, lean, device, disable_fusion, dims) {
            Ok(session) => session,
            Err(e) if device != Device::Cpu => {
                fallback = Some(e);
                used = Device::Cpu;
                api.session_on(&env, model, threads, lean, Device::Cpu, false, &[])?
            }
            Err(e) => return Err(e),
        };
        Ok(Self {
            session,
            memory,
            _env: env,
            api,
            model: model.to_owned(),
            threads,
            lean,
            device: used,
            _dims: dims.iter().map(|(n, v)| ((*n).to_owned(), *v)).collect(),
            fallback,
        })
    }
    fn run(&mut self, mut call: impl FnMut(&ort::Api, &ort::Owned, &ort::Owned) -> Result<(), String>) -> Result<(), String> {
        match call(&self.api, &self.session, &self.memory) {
            Err(e) if self.device != Device::Cpu => {
                self.session = self.api.session_on(&self._env, &self.model, self.threads, self.lean, Device::Cpu, false, &[])?;
                self.device = Device::Cpu;
                self.fallback = Some(e);
                call(&self.api, &self.session, &self.memory)
            }
            other => other,
        }
    }
}

/// What each model ended up on, and why a DirectML model moved to the CPU.
pub trait Placement {
    fn device(&self) -> Device;
    fn take_fallback(&mut self) -> Option<String>;
}
macro_rules! placement {
    ($t:ty) => {
        impl Placement for $t {
            fn device(&self) -> Device {
                self.net.device
            }
            fn take_fallback(&mut self) -> Option<String> {
                self.net.fallback.take()
            }
        }
    };
}

/// RT-DETRv4-X Manga109-s: the INT8 graph on the CPU, or the GPU pack's
/// FP32 graph (model-dml.onnx) on DirectML. Same inputs and outputs.
pub struct RtDetr {
    net: Net,
    size: usize,
    pub threshold: f32,
    /// Look once more when someone was found but not surely (`read_page`). Off here: this model
    /// runs on the CPU, where the second run would double the wait on a phone.
    pub second_look: bool,
    name: &'static str,
}

impl RtDetr {
    pub fn open(library: &str, model: &Path, size: usize, threads: i32, lean: bool) -> Result<Self, String> {
        Self::open_on(library, model, size, threads, lean, Device::Cpu)
    }
    pub fn open_on(library: &str, model: &Path, size: usize, threads: i32, lean: bool, device: Device) -> Result<Self, String> {
        let net = Net::open(library, model, threads, lean, device, false, &[(c"N", 1)])?;
        let name = if model.to_string_lossy().contains("int8") { "rtdetr-int8" } else { "rtdetr" };
        Ok(Self { net, size, threshold: 0.35, second_look: false, name })
    }

    /// One run of the model on `page` as it is.
    pub fn look(&mut self, page: &Luma) -> Result<Detections, String> {
        const Q: usize = 300;
        let images = rtdetr::input(page, self.size);
        let sizes = rtdetr::target_size(page).to_vec();
        let (mut labels, mut boxes, mut scores) = (vec![0i64; Q], vec![0f32; Q * 4], vec![0f32; Q]);
        let s = self.size as i64;
        self.net.run(|api, session, memory| {
            let (mut images, mut sizes) = (images.clone(), sizes.clone());
            api.run_typed(
                session,
                memory,
                &mut [(c"images", &[1, 3, s, s], ort::Data::F32(&mut images)), (c"orig_target_sizes", &[1, 2], ort::Data::I64(&mut sizes))],
                &mut [
                    (c"labels", &[1, Q as i64], ort::Data::I64(&mut labels)),
                    (c"boxes", &[1, Q as i64, 4], ort::Data::F32(&mut boxes)),
                    (c"scores", &[1, Q as i64], ort::Data::F32(&mut scores)),
                ],
            )
        })?;
        Ok(rtdetr::decode(&labels, &boxes, &scores, self.threshold))
    }
}
placement!(RtDetr);

impl PeopleDetector for RtDetr {
    fn name(&self) -> &str {
        self.name
    }
    fn finds_layout(&self) -> bool {
        true
    }
    fn detect(&mut self, page: &Luma) -> Result<Detections, String> {
        read_page(page, self.second_look, |p| self.look(p))
    }
}

/// Reads a page as the Windows app does: one taller than wide beside itself (`rtdetr::doubled`)
/// and, with `second_look`, once more in halves when someone was found but not surely. That
/// second run costs as much as the first.
fn read_page(page: &Luma, second_look: bool, mut look: impl FnMut(&Luma) -> Result<Detections, String>) -> Result<Detections, String> {
    let Some((pair, width)) = rtdetr::doubled(page) else { return look(page) };
    let mut found = rtdetr::single(look(&pair)?, width);
    if second_look && rtdetr::unsure(&found) {
        let (parts, below) = rtdetr::halves(page);
        rtdetr::surer(&mut found, &look(&parts)?, width, below);
    }
    Ok(found)
}

/// SmilingWolf wd-swinv2-tagger-v3 (Apache-2.0): dynamic INT8 on the CPU,
/// or the GPU pack's FP32 graph on DirectML. The expression of each seen
/// face, batched per panel like the GPU worker.
pub struct WdTagger {
    net: Net,
    tags: std::collections::HashMap<String, usize>,
    classes: usize,
    /// Largest batch per run (memory grows with it).
    pub batch: usize,
}

impl WdTagger {
    pub const SIZE: usize = 448;

    pub fn open(library: &str, model: &Path, tags_csv: &Path, threads: i32, lean: bool) -> Result<Self, String> {
        Self::open_on(library, model, tags_csv, threads, lean, Device::Cpu)
    }
    pub fn open_on(library: &str, model: &Path, tags_csv: &Path, threads: i32, lean: bool, device: Device) -> Result<Self, String> {
        let text = std::fs::read_to_string(tags_csv).map_err(|e| format!("{}: {e}", tags_csv.display()))?;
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
        let net = Net::open(library, model, threads, lean, device, false, &[])?;
        Ok(Self { net, tags, classes, batch: 4 })
    }
}
placement!(WdTagger);

impl Tagger for WdTagger {
    fn scores(&mut self, crops: &[Rgb], names: &[&str]) -> Result<Vec<Scores>, String> {
        let s = Self::SIZE;
        let wanted: Vec<(&str, usize)> = names.iter().filter_map(|n| self.tags.get(*n).map(|i| (*n, *i))).collect();
        let mut out = Vec::with_capacity(crops.len());
        for chunk in crops.chunks(self.batch.max(1)) {
            let n = chunk.len();
            let mut input = Vec::with_capacity(n * s * s * 3);
            for c in chunk {
                expression::tagger_input(c, s, &mut input);
            }
            let mut probs = vec![0f32; n * self.classes];
            let classes = self.classes as i64;
            self.net.run(|api, session, memory| {
                let mut input = input.clone();
                api.run_typed(
                    session,
                    memory,
                    &mut [(c"input", &[n as i64, s as i64, s as i64, 3], ort::Data::F32(&mut input))],
                    &mut [(c"output", &[n as i64, classes], ort::Data::F32(&mut probs))],
                )
            })?;
            for row in probs.chunks(self.classes) {
                out.push(Scores(wanted.iter().map(|(name, i)| (name.to_string(), row[*i])).collect()));
            }
        }
        Ok(out)
    }
}

/// Koharu layout (RF-DETR, Apache-2.0): text, onomatopoeia and balloons.
/// The bundled graph is the 768 px INT8 detector, whose glyph masks come
/// from the ink; the GPU pack's 1296 px graph runs with its mask head, as
/// the Python worker did.
pub struct Koharu {
    net: Net,
    head: Option<Net>,
    pub size: usize,
    pub threshold: f32,
    name: &'static str,
}

impl Koharu {
    pub fn open(library: &str, model: &Path, threads: i32, lean: bool) -> Result<Self, String> {
        Self::open_on(library, model, threads, lean, Device::Cpu)
    }
    pub fn open_on(library: &str, model: &Path, threads: i32, lean: bool, device: Device) -> Result<Self, String> {
        let net = Net::open(library, model, threads, lean, device, false, &[])?;
        Ok(Self { net, head: None, size: 768, threshold: 0.35, name: "koharu-layout-768-int8" })
    }
    /// koharu-layout-highres-dml.onnx (1296 px) and its mask head.
    pub fn open_highres(library: &str, model: &Path, head: &Path, threads: i32, device: Device) -> Result<Self, String> {
        // Fused, the DirectML partition keeps every attention chunk alive at once.
        let net = Net::open(library, model, threads, false, device, true, &[])?;
        let head = Net::open(library, head, threads, false, device, false, &[])?;
        Ok(Self { net, head: Some(head), size: 1296, threshold: 0.35, name: "koharu-layout-highres" })
    }
    pub fn head_fallback(&mut self) -> Option<String> {
        self.head.as_mut().and_then(|h| h.fallback.take())
    }
}
placement!(Koharu);

impl LetterDetector for Koharu {
    fn name(&self) -> &str {
        self.name
    }
    fn detect(&mut self, page: &Rgb) -> Result<Letters, String> {
        const Q: usize = 300;
        const C: usize = 5;
        let s = self.size as i64;
        let input = sfx::koharu_input(page, self.size);
        let (mut dets, mut labels) = (vec![0f32; Q * 4], vec![0f32; Q * C]);
        let Some(head) = self.head.as_mut() else {
            self.net.run(|api, session, memory| {
                let mut input = input.clone();
                api.run_typed(
                    session,
                    memory,
                    &mut [(c"input", &[1, 3, s, s], ort::Data::F32(&mut input))],
                    &mut [(c"dets", &[1, Q as i64, 4], ort::Data::F32(&mut dets)), (c"labels", &[1, Q as i64, C as i64], ort::Data::F32(&mut labels))],
                )
            })?;
            return Ok(sfx::koharu_decode(page, &dets, &labels, C, self.threshold));
        };
        // The highres graph: 108x108 features (1296 / 12), 256 channels.
        let g = (self.size / 12) as i64;
        let mut spatial = vec![0f32; (256 * g * g) as usize];
        let mut query = vec![0f32; Q * 256];
        self.net.run(|api, session, memory| {
            let mut input = input.clone();
            api.run_typed(
                session,
                memory,
                &mut [(c"pixel_values", &[1, 3, s, s], ort::Data::F32(&mut input))],
                &mut [
                    (c"pred_logits", &[1, Q as i64, C as i64], ort::Data::F32(&mut labels)),
                    (c"pred_boxes", &[1, Q as i64, 4], ort::Data::F32(&mut dets)),
                    (c"spatial_features", &[1, 256, g, g], ort::Data::F32(&mut spatial)),
                    (c"query_features", &[1, Q as i64, 256], ort::Data::F32(&mut query)),
                ],
            )
        })?;
        let traced = sfx::koharu_traced(&dets, &labels, C, self.threshold);
        if traced.is_empty() {
            return Ok(sfx::koharu_decode(page, &dets, &labels, C, self.threshold));
        }
        // DirectML prepares the head again for each query count; padding to a
        // power of two keeps it to a few shapes.
        let mut bucket = 8;
        while bucket < traced.len() {
            bucket *= 2;
        }
        let mut queries = vec![0f32; bucket * 256];
        for (k, &i) in traced.iter().enumerate() {
            queries[k * 256..(k + 1) * 256].copy_from_slice(&query[i * 256..(i + 1) * 256]);
        }
        let side = (g * 3) as usize;
        let mut masks = vec![0f32; bucket * side * side];
        head.run(|api, session, memory| {
            let (mut spatial, mut queries) = (spatial.clone(), queries.clone());
            api.run_typed(
                session,
                memory,
                &mut [
                    (c"spatial_features", &[1, 256, g, g], ort::Data::F32(&mut spatial)),
                    (c"query_features", &[1, bucket as i64, 256], ort::Data::F32(&mut queries)),
                ],
                &mut [(c"mask_logits", &[1, bucket as i64, side as i64, side as i64], ort::Data::F32(&mut masks))],
            )
        })?;
        let (width, height) = (page.w, page.h);
        Ok(sfx::koharu_decode_with(page, &dets, &labels, C, self.threshold, &mut |i, (x0, y0, bw, bh)| {
            let k = traced.iter().position(|&t| t == i)?;
            let grid = &masks[k * side * side..(k + 1) * side * side];
            Some(grid_mask(grid, side, width, height, (x0 as usize, y0 as usize, bw as usize, bh as usize)))
        }))
    }
}

/// Koharu 768 split in two: the backbone (DINOv2 and the projector, nearly all
/// of the work) as an `Encoder` outside ONNX Runtime (LiteRT on the GPU), and
/// the transformer decoder (koharu-768-dec.onnx) on ONNX Runtime's CPU.
/// The encoder takes the page as NCHW float [1, 3, 768, 768] (as `koharu_input`)
/// and returns the features as NHWC [1, 64, 64, 256]; the decoder takes them
/// as NCHW ("features") and gives "dets" and "labels" like the whole graph.
pub struct KoharuSplit {
    enc: Box<dyn Encoder>,
    dec: Net,
    pub size: usize,
    pub threshold: f32,
    name: String,
}

pub const KOHARU_FEAT: usize = 256;

impl KoharuSplit {
    pub fn open(library: &str, decoder: &Path, enc: Box<dyn Encoder>, threads: i32, lean: bool) -> Result<Self, String> {
        let dec = Net::open(library, decoder, threads, lean, Device::Cpu, false, &[])?;
        let name = format!("koharu-768-{}", enc.label());
        Ok(Self { enc, dec, size: 768, threshold: 0.35, name })
    }

    /// The encoder's features for the page, NCHW [256, side, side] (side = size / 12).
    pub fn encode(&mut self, page: &Rgb) -> Result<Vec<f32>, String> {
        let input = sfx::koharu_input(page, self.size);
        let nhwc = self.enc.run(&input)?;
        let side = self.size / 12;
        let c = KOHARU_FEAT;
        if nhwc.len() != c * side * side {
            return Err(format!("encoder returned {} values, expected {}", nhwc.len(), c * side * side));
        }
        Ok(nhwc_to_nchw(&nhwc, side * side, c))
    }

    /// dets and labels from the features `encode` gave.
    pub fn decode(&mut self, page: &Rgb, features: &[f32]) -> Result<Letters, String> {
        const Q: usize = 300;
        const C: usize = 5;
        let g = (self.size / 12) as i64;
        let (mut dets, mut labels) = (vec![0f32; Q * 4], vec![0f32; Q * C]);
        self.dec.run(|api, session, memory| {
            let mut f = features.to_vec();
            api.run_typed(
                session,
                memory,
                &mut [(c"features", &[1, KOHARU_FEAT as i64, g, g], ort::Data::F32(&mut f))],
                &mut [(c"dets", &[1, Q as i64, 4], ort::Data::F32(&mut dets)), (c"labels", &[1, Q as i64, C as i64], ort::Data::F32(&mut labels))],
            )
        })?;
        Ok(sfx::koharu_decode(page, &dets, &labels, C, self.threshold))
    }
}

/// [pixels, channels] to [channels, pixels].
pub fn nhwc_to_nchw(v: &[f32], pixels: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0f32; v.len()];
    for p in 0..pixels {
        let row = &v[p * channels..(p + 1) * channels];
        for (c, &x) in row.iter().enumerate() {
            out[c * pixels + p] = x;
        }
    }
    out
}

impl Placement for KoharuSplit {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn take_fallback(&mut self) -> Option<String> {
        None
    }
}

impl LetterDetector for KoharuSplit {
    fn name(&self) -> &str {
        &self.name
    }
    fn detect(&mut self, page: &Rgb) -> Result<Letters, String> {
        let f = self.encode(page)?;
        self.decode(page, &f)
    }
}

/// inference.LayoutDetector: the page-wide mask grid cut to the box.
fn grid_mask(grid: &[f32], side: usize, width: usize, height: usize, (x0, y0, bw, bh): (usize, usize, usize, usize)) -> Mask {
    let (x1, y1) = (x0 + bw, y0 + bh);
    let gx0 = x0 * side / width;
    let gy0 = y0 * side / height;
    let gx1 = (gx0 + 1).max((x1 * side).div_ceil(width)).min(side);
    let gy1 = (gy0 + 1).max((y1 * side).div_ceil(height)).min(side);
    let (cw, ch) = (gx1.saturating_sub(gx0).max(1), gy1.saturating_sub(gy0).max(1));
    let mut cells = Plane::new(cw, ch, 0.);
    for y in 0..ch {
        for x in 0..cw {
            let (gx, gy) = ((gx0 + x).min(side - 1), (gy0 + y).min(side - 1));
            cells.v[y * cw + x] = if grid[gy * side + gx] > 0. { 255. } else { 0. };
        }
    }
    let fw = ((cw as f64) * width as f64 / side as f64).round().max(1.) as usize;
    let fh = ((ch as f64) * height as f64 / side as f64).round().max(1.) as usize;
    let full = cells.resize(fw, fh, Filter::Bilinear, None, true);
    let ox = (x0 as f64 - gx0 as f64 * width as f64 / side as f64).round() as i64;
    let oy = (y0 as f64 - gy0 as f64 * height as f64 / side as f64).round() as i64;
    Mask::from_fn(bw, bh, |x, y| {
        let (fx, fy) = (ox + x as i64, oy + y as i64);
        fx >= 0 && fy >= 0 && (fx as usize) < full.w && (fy as usize) < full.h && full.at(fx as usize, fy as usize) > 127.
    })
}

/// skytnt/anime-seg ISNet (Apache-2.0), from the GPU pack: soft character
/// silhouettes, as the Python worker made them.
pub struct IsNet {
    net: Net,
}

impl IsNet {
    pub const SIZE: usize = 1024;
    pub fn open(library: &str, model: &Path, threads: i32, device: Device) -> Result<Self, String> {
        Ok(Self { net: Net::open(library, model, threads, false, device, false, &[])? })
    }
}
placement!(IsNet);

impl ccm_motion_core::silhouette::Segmenter for IsNet {
    fn segment(&mut self, image: &Rgb) -> Result<Vec<f32>, String> {
        let s = Self::SIZE;
        let (w, h) = (image.w, image.h);
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let scale = s as f64 / w.max(h) as f64;
        let nw = ((w as f64 * scale).round() as usize).clamp(1, s);
        let nh = ((h as f64 * scale).round() as usize).clamp(1, s);
        let small = image.resize(nw, nh, Filter::Bilinear, None);
        let mut input = vec![0f32; 3 * s * s];
        for y in 0..nh {
            for x in 0..nw {
                let p = &small.px[3 * (y * nw + x)..][..3];
                for c in 0..3 {
                    input[c * s * s + y * s + x] = p[c] as f32 / 255.;
                }
            }
        }
        let mut mask = vec![0f32; s * s];
        self.net.run(|api, session, memory| {
            let mut input = input.clone();
            api.run_typed(
                session,
                memory,
                &mut [(c"img", &[1, 3, s as i64, s as i64], ort::Data::F32(&mut input))],
                &mut [(c"mask", &[1, 1, s as i64, s as i64], ort::Data::F32(&mut mask))],
            )
        })?;
        let mut cut = Plane::new(nw, nh, 0.);
        for y in 0..nh {
            for x in 0..nw {
                cut.v[y * nw + x] = (mask[y * s + x].clamp(0., 1.) * 255.).trunc();
            }
        }
        let full = cut.resize(w, h, Filter::Bilinear, None, true);
        Ok(full.v.iter().map(|v| v / 255.).collect())
    }
}

/// The first, heavy part of RT-DETR (backbone and encoder, about nine tenths
/// of the work) run outside ONNX Runtime, for example by LiteRT on the GPU.
/// Takes the page as NHWC float [1, size, size, 3] and returns the three
/// encoder feature maps, concatenated largest first.
pub trait Encoder: Send {
    fn run(&mut self, nhwc: &[f32]) -> Result<Vec<f32>, String>;
    fn label(&self) -> &str;
}

/// RT-DETR split in two: `Encoder` for the backbone and encoder, and the
/// decoder (rtdetr-640-dec.onnx) on ONNX Runtime's CPU. The postprocessor
/// of the full graph (top 300 of sigmoid scores over queries × classes,
/// boxes from cx,cy,w,h to page pixels) is done here.
pub struct RtDetrSplit {
    enc: Box<dyn Encoder>,
    dec: Net,
    size: usize,
    pub threshold: f32,
    /// As `RtDetr::second_look`. On here: the GPU takes the heavy half of the run.
    pub second_look: bool,
    name: String,
}

/// The decoder's inputs: name and channels × side × side for a 640 input.
pub const SPLIT_FEATURES: [(&CStr, usize); 3] = [
    (c"/model/encoder/fpn_blocks.1/cv4/act/Mul_output_0", 80),
    (c"/model/encoder/pan_blocks.0/cv4/act/Mul_output_0", 40),
    (c"/model/encoder/pan_blocks.1/cv4/act/Mul_output_0", 20),
];
const SPLIT_CHANNELS: usize = 384;

impl RtDetrSplit {
    pub fn open(library: &str, decoder: &Path, enc: Box<dyn Encoder>, threads: i32, lean: bool) -> Result<Self, String> {
        let dec = Net::open(library, decoder, threads, lean, Device::Cpu, false, &[])?;
        let name = format!("rtdetr-{}", enc.label());
        Ok(Self { enc, dec, size: 640, threshold: 0.35, second_look: true, name })
    }
}
impl Placement for RtDetrSplit {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn take_fallback(&mut self) -> Option<String> {
        None
    }
}

/// labels, boxes (xyxy, page pixels) and scores like the full graph's outputs.
pub fn split_postprocess(logits: &[f32], boxes: &[f32], w: f32, h: f32) -> (Vec<i64>, Vec<f32>, Vec<f32>) {
    const Q: usize = 300;
    let classes = logits.len() / Q;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let sig = |v: f32| 1. / (1. + (-v).exp());
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(Q);
    let (mut l, mut b, mut s) = (Vec::with_capacity(Q), Vec::with_capacity(Q * 4), Vec::with_capacity(Q));
    for i in idx {
        let (q, c) = (i / classes, i % classes);
        let bx = &boxes[q * 4..q * 4 + 4];
        l.push(c as i64);
        s.push(sig(logits[i]));
        b.extend_from_slice(&[(bx[0] - bx[2] / 2.) * w, (bx[1] - bx[3] / 2.) * h, (bx[0] + bx[2] / 2.) * w, (bx[1] + bx[3] / 2.) * h]);
    }
    (l, b, s)
}

/// NHWC input (1, size, size, 3) of the split model: the very pixels `rtdetr::input` gives the
/// whole one, so the GPU and the CPU read the same page (the GPU trial compares their answers).
fn split_input(page: &Luma, size: usize) -> Vec<f32> {
    rtdetr::input(page, size)[..size * size].iter().flat_map(|&v| [v; 3]).collect()
}

impl RtDetrSplit {
    /// One run of the model on `page` as it is.
    pub fn look(&mut self, page: &Luma) -> Result<Detections, String> {
        const Q: usize = 300;
        let s = self.size;
        let feats = self.enc.run(&split_input(page, s))?;
        // Each map by its size (80², 40², 20² × 384 for 640).
        let mut maps: Vec<Vec<f32>> = Vec::new();
        let sizes: Vec<usize> = SPLIT_FEATURES.iter().map(|&(_, side)| SPLIT_CHANNELS * side * side * s / 640 * s / 640).collect();
        if feats.len() != sizes.iter().sum::<usize>() {
            return Err(format!("encoder returned {} values, expected {}", feats.len(), sizes.iter().sum::<usize>()));
        }
        // The encoder returns the maps largest first.
        let mut order: Vec<usize> = (0..3).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(sizes[i]));
        let mut at = 0;
        let mut by_size = vec![Vec::new(); 3];
        for &i in &order {
            by_size[i] = feats[at..at + sizes[i]].to_vec();
            at += sizes[i];
        }
        maps.extend(by_size);
        let (mut logits, mut boxes) = (vec![0f32; Q * 4], vec![0f32; Q * 4]);
        let shapes: Vec<[i64; 4]> = SPLIT_FEATURES.iter().map(|&(_, side)| [1, SPLIT_CHANNELS as i64, (side * s / 640) as i64, (side * s / 640) as i64]).collect();
        self.dec.run(|api, session, memory| {
            let mut m = maps.clone();
            let (a, rest) = m.split_at_mut(1);
            let (b, c) = rest.split_at_mut(1);
            api.run_typed(
                session,
                memory,
                &mut [
                    (SPLIT_FEATURES[0].0, &shapes[0], ort::Data::F32(&mut a[0])),
                    (SPLIT_FEATURES[1].0, &shapes[1], ort::Data::F32(&mut b[0])),
                    (SPLIT_FEATURES[2].0, &shapes[2], ort::Data::F32(&mut c[0])),
                ],
                &mut [
                    (c"logits", &[1, Q as i64, 4], ort::Data::F32(&mut logits)),
                    (c"pred_boxes", &[1, Q as i64, 4], ort::Data::F32(&mut boxes)),
                ],
            )
        })?;
        let (l, b, sc) = split_postprocess(&logits, &boxes, page.w as f32, page.h as f32);
        Ok(rtdetr::decode(&l, &b, &sc, self.threshold))
    }
}

impl PeopleDetector for RtDetrSplit {
    fn name(&self) -> &str {
        &self.name
    }
    fn finds_layout(&self) -> bool {
        true
    }
    fn detect(&mut self, page: &Luma) -> Result<Detections, String> {
        read_page(page, self.second_look, |p| self.look(p))
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;
    struct OrtEnc(Net);
    unsafe impl Send for OrtEnc {}
    impl Encoder for OrtEnc {
        fn run(&mut self, nhwc: &[f32]) -> Result<Vec<f32>, String> {
            let s = 640usize;
            let mut nchw = vec![0f32; 3 * s * s];
            for i in 0..s * s {
                for c in 0..3 {
                    nchw[c * s * s + i] = nhwc[i * 3 + c];
                }
            }
            let mut outs: Vec<Vec<f32>> = SPLIT_FEATURES.iter().map(|&(_, side)| vec![0f32; 384 * side * side]).collect();
            let shapes: Vec<[i64; 4]> = SPLIT_FEATURES.iter().map(|&(_, side)| [1, 384, side as i64, side as i64]).collect();
            self.0.run(|api, session, memory| {
                let mut x = nchw.clone();
                let (a, rest) = outs.split_at_mut(1);
                let (b, c) = rest.split_at_mut(1);
                api.run_typed(session, memory, &mut [(c"images", &[1, 3, 640, 640], ort::Data::F32(&mut x))], &mut [
                    (SPLIT_FEATURES[0].0, &shapes[0], ort::Data::F32(&mut a[0])),
                    (SPLIT_FEATURES[1].0, &shapes[1], ort::Data::F32(&mut b[0])),
                    (SPLIT_FEATURES[2].0, &shapes[2], ort::Data::F32(&mut c[0])),
                ])
            })?;
            // shuffle the order on purpose: smallest first
            Ok(outs.into_iter().flatten().collect())
        }
        fn label(&self) -> &str {
            "ort"
        }
    }
    /// CCM_ORT_LIB, CCM_RT_DIR (rtA.onnx, rtB.onnx, rt640-fp32.onnx), CCM_PAGE (gray u32 w,h + px)
    #[test]
    #[ignore]
    fn split_matches_full() {
        let lib = std::env::var("CCM_ORT_LIB").unwrap();
        let dir = PathBuf::from(std::env::var("CCM_RT_DIR").unwrap());
        let raw = std::fs::read(std::env::var("CCM_PAGE").unwrap()).unwrap();
        let w = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let h = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let page = Luma { w, h, px: raw[8..8 + w * h].to_vec() };
        let enc = OrtEnc(Net::open(&lib, &dir.join("rtA.onnx"), 4, true, Device::Cpu, false, &[]).unwrap());
        let mut s = RtDetrSplit::open(&lib, &dir.join("rtB.onnx"), Box::new(enc), 4, true).unwrap();
        let mut f = RtDetr::open(&lib, &dir.join("rt640-fp32.onnx"), 640, 4, true).unwrap();
        s.threshold = 0.2;
        f.threshold = 0.2;
        let a = f.look(&page).unwrap();
        let b = s.look(&page).unwrap();
        let n = |d: &Detections| (d.bodies.len(), d.faces.len(), d.frames.len(), d.text.len());
        eprintln!("full {:?} split {:?}", n(&a), n(&b));
        assert_eq!(n(&a), n(&b));
        for (x, y) in a.faces.iter().zip(&b.faces) {
            assert!((x.0 - y.0).abs() < 1e-3 && (0..4).all(|k| (x.1[k] - y.1[k]).abs() < 0.5), "{x:?} {y:?}");
        }
    }
    struct KoharuOrtEnc(Net);
    unsafe impl Send for KoharuOrtEnc {}
    impl Encoder for KoharuOrtEnc {
        fn run(&mut self, nchw: &[f32]) -> Result<Vec<f32>, String> {
            let mut out = vec![0f32; 256 * 64 * 64];
            self.0.run(|api, session, memory| {
                let mut x = nchw.to_vec();
                api.run_typed(session, memory, &mut [(c"input", &[1, 3, 768, 768], ort::Data::F32(&mut x))], &mut [(
                    c"/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1_output_0",
                    &[1, 256, 64, 64],
                    ort::Data::F32(&mut out),
                )])
            })?;
            // the LiteRT encoder gives NHWC
            let mut nhwc = vec![0f32; out.len()];
            for c in 0..256 {
                for p in 0..64 * 64 {
                    nhwc[p * 256 + c] = out[c * 64 * 64 + p];
                }
            }
            Ok(nhwc)
        }
        fn label(&self) -> &str {
            "ort"
        }
    }
    /// CCM_ORT_LIB, CCM_KH_DIR (enc.onnx, koharu-768-dec.onnx, full.onnx = the whole FP32 graph), CCM_RGB (u32 w,h + rgb px)
    #[test]
    #[ignore]
    fn koharu_split_matches_full() {
        let lib = std::env::var("CCM_ORT_LIB").unwrap();
        let dir = PathBuf::from(std::env::var("CCM_KH_DIR").unwrap());
        let raw = std::fs::read(std::env::var("CCM_RGB").unwrap()).unwrap();
        let w = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let h = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let page = Rgb { w, h, px: raw[8..8 + w * h * 3].to_vec() };
        let enc = KoharuOrtEnc(Net::open(&lib, &dir.join("enc.onnx"), 4, true, Device::Cpu, false, &[]).unwrap());
        let mut s = KoharuSplit::open(&lib, &dir.join("koharu-768-dec.onnx"), Box::new(enc), 4, true).unwrap();
        let mut f = Koharu::open(&lib, &dir.join("full.onnx"), 4, true).unwrap();
        let a = f.detect(&page).unwrap();
        let b = s.detect(&page).unwrap();
        let n = |l: &Letters| (l.text.len(), l.sound.len(), l.bubble.len());
        eprintln!("full {:?} split {:?}", n(&a), n(&b));
        assert_eq!(n(&a), n(&b));
    }
}

#[cfg(test)]
mod read_page_tests {
    use super::*;

    #[test]
    fn the_split_model_sees_the_pixels_of_the_whole_one() {
        // Lines one pixel wide, four pixels apart, shrunk to a quarter: picking pixels loses them.
        let page = Luma { w: 64, h: 64, px: (0..64 * 64).map(|i| if i % 64 % 4 == 0 { 0 } else { 255 }).collect() };
        let (split, whole) = (split_input(&page, 16), rtdetr::input(&page, 16));
        assert_eq!(split.len(), whole.len());
        for (i, rgb) in split.chunks_exact(3).enumerate() {
            assert_eq!(rgb, [whole[i], whole[256 + i], whole[512 + i]], "pixel {i}");
        }
        assert!(split.iter().all(|&v| v < 0.9), "the lines are still there");
    }

    /// Runs `read_page` with one body scored `score` on each copy; the sizes the model saw.
    fn sizes(page: Luma, second_look: bool, score: f32) -> (Vec<(usize, usize)>, Detections) {
        let mut seen = Vec::new();
        let found = read_page(&page, second_look, |p| {
            seen.push((p.w, p.h));
            let half = p.w as f32 / 2.;
            let bodies = vec![(score, [1., 1., half - 1., p.h as f32 - 1.]), (score, [half + 1., 1., p.w as f32 - 1., p.h as f32 - 1.])];
            Ok(Detections { bodies, ..Default::default() })
        });
        (seen, found.unwrap())
    }

    #[test]
    fn the_second_look_is_only_for_people_who_are_not_sure() {
        let tall = || Luma { w: 20, h: 30, px: vec![0; 600] };
        let (seen, found) = sizes(tall(), true, 0.9);
        assert_eq!(seen, [(40, 30)], "beside itself, once");
        assert_eq!(found.bodies.len(), 1, "both copies are one person");
        assert!(found.bodies[0].1[2] <= 20., "in the page's own pixels");
        assert_eq!(sizes(tall(), true, 0.3).0, [(40, 30), (40, 17)]);
        assert_eq!(sizes(tall(), false, 0.3).0, [(40, 30)], "not on the CPU");
        let (seen, found) = sizes(Luma { w: 30, h: 20, px: vec![0; 600] }, true, 0.3);
        assert_eq!((seen, found.bodies.len()), (vec![(30, 20)], 2), "a wide page as it is");
    }
}
