//! On the device: the user's own V6 (v6_generator.onnx) → a GPU model (.tfl).
//!
//! The APK carries only a template: the GPU graph of V6 with every weight cut
//! out (no weight of the original is in it). This reads the weights from the
//! user's file, applies the same small float32 steps the cloud tool used
//! (BatchNorm → mul/add, layer scale into the conv, channel order of
//! DepthToSpace, a sigmoid gate) and writes them into the holes.
//!
//! Template ("CCMV6TP2", little endian):
//!   magic[8] u32 version u64 out_size
//!   u32 n_values, per value: u8 kind; kind 0 (source): str name, u8 nd, u32 dims[nd];
//!     other kinds: u8 n_in, u32 in[n_in], f32 p0, f32 p1, u32 r
//!   u32 n_holes, per hole: u64 off u64 len u32 value u8 nd u32 shape[nd] u8 perm[nd]
//!   u64 skel_len, skeleton (the model file with the holes taken out)
//! str = u16 len + bytes.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

const MAGIC: &[u8; 8] = b"CCMV6TP2";

/// 0..=1000 while converting.
pub static PROGRESS: AtomicU32 = AtomicU32::new(0);

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err(tr!("雛形が途中で切れています", "The template is cut short", "模板不完整"));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

enum Value {
    Source { name: String, dims: Vec<usize> },
    Step { kind: u8, inputs: Vec<usize>, p0: f32, p1: f32, r: usize },
}

struct Hole {
    off: u64,
    len: u64,
    value: usize,
    shape: Vec<usize>,
    perm: Vec<usize>,
}

struct Template<'a> {
    out_size: u64,
    values: Vec<Value>,
    holes: Vec<Hole>,
    skel: &'a [u8],
}

fn parse_template(b: &[u8]) -> Result<Template<'_>, String> {
    let mut r = Rd { b, p: 0 };
    if r.take(8)? != MAGIC {
        return Err(tr!("雛形の形式が違います", "The template has the wrong format", "模板格式不对"));
    }
    let ver = r.u32()?;
    if ver != 1 {
        return Err(tr!("雛形の版 {ver} は読めません", "Template version {ver} cannot be read", "无法读取模板版本 {ver}"));
    }
    let out_size = r.u64()?;
    let nv = r.u32()? as usize;
    let mut values = Vec::with_capacity(nv);
    for i in 0..nv {
        let kind = r.u8()?;
        if kind == 0 {
            let n = r.u16()? as usize;
            let name = String::from_utf8(r.take(n)?.to_vec()).map_err(|_| tr!("雛形の名前が壊れています", "A name in the template is broken", "模板中的名称已损坏"))?;
            let nd = r.u8()? as usize;
            let dims = (0..nd).map(|_| r.u32().map(|d| d as usize)).collect::<Result<_, _>>()?;
            values.push(Value::Source { name, dims });
        } else {
            let n = r.u8()? as usize;
            let inputs: Vec<usize> = (0..n).map(|_| r.u32().map(|d| d as usize)).collect::<Result<_, _>>()?;
            if inputs.iter().any(|&x| x >= i) {
                return Err(tr!("雛形の計算の順が壊れています", "The order of steps in the template is broken", "模板的计算顺序已损坏"));
            }
            let p0 = r.f32()?;
            let p1 = r.f32()?;
            let rr = r.u32()? as usize;
            values.push(Value::Step { kind, inputs, p0, p1, r: rr });
        }
    }
    let nh = r.u32()? as usize;
    let mut holes = Vec::with_capacity(nh);
    let mut last_end = 0u64;
    for _ in 0..nh {
        let off = r.u64()?;
        let len = r.u64()?;
        let value = r.u32()? as usize;
        let nd = r.u8()? as usize;
        let shape: Vec<usize> = (0..nd).map(|_| r.u32().map(|d| d as usize)).collect::<Result<_, _>>()?;
        let perm: Vec<usize> = (0..nd).map(|_| r.u8().map(|d| d as usize)).collect::<Result<_, _>>()?;
        let count: usize = shape.iter().product();
        let mut seen = vec![false; nd];
        for &p in &perm {
            if p >= nd || seen[p] {
                return Err(tr!("雛形の並べ方が壊れています", "The layout in the template is broken", "模板的排列已损坏"));
            }
            seen[p] = true;
        }
        if value >= values.len() || off < last_end || len != count as u64 * 4 {
            return Err(tr!("雛形の穴の情報が壊れています", "The slots in the template are broken", "模板的空位信息已损坏"));
        }
        last_end = off + len;
        holes.push(Hole { off, len, value, shape, perm });
    }
    let sl = r.u64()? as usize;
    let skel = r.take(sl)?;
    let filled: u64 = holes.iter().map(|h| h.len).sum();
    if skel.len() as u64 + filled != out_size || last_end > out_size {
        return Err(tr!("雛形の大きさが合いません", "The template has the wrong size", "模板大小不符"));
    }
    Ok(Template { out_size, values, holes, skel })
}

// ---------- the user's ONNX file (only the initializers are read) ----------

struct Mapped {
    ptr: *mut libc::c_void,
    len: usize,
}
impl Mapped {
    fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| tr!("V6 を開けません: {e}", "Cannot open V6: {e}", "无法打开 V6: {e}"))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len == 0 {
            return Err(tr!("V6 のファイルが空です", "The V6 file is empty", "V6 文件为空"));
        }
        use std::os::unix::io::AsRawFd;
        // SAFETY: read-only private mapping of a file we keep open until mmap returns.
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr == libc::MAP_FAILED {
            return Err(tr!("V6 を読み込めません（メモリ）", "Cannot load V6 (memory)", "无法加载 V6（内存）"));
        }
        Ok(Self { ptr, len })
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping lives as long as self.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}
impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: mapped in open with this length.
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

fn varint(b: &[u8], p: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for s in 0..10 {
        let c = *b.get(*p).ok_or_else(|| tr!("V6 のファイルが壊れています", "The V6 file is broken", "V6 文件已损坏"))?;
        *p += 1;
        v |= ((c & 0x7f) as u64) << (7 * s);
        if c & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(tr!("V6 のファイルが壊れています", "The V6 file is broken", "V6 文件已损坏"))
}

/// Calls f(field, wire, value-or-bytes) for each field of one protobuf message.
fn fields<'a>(b: &'a [u8], mut f: impl FnMut(u64, u8, u64, &'a [u8]) -> Result<(), String>) -> Result<(), String> {
    let mut p = 0;
    while p < b.len() {
        let key = varint(b, &mut p)?;
        let (field, wire) = (key >> 3, (key & 7) as u8);
        match wire {
            0 => {
                let v = varint(b, &mut p)?;
                f(field, 0, v, &[])?;
            }
            1 => {
                p += 8;
            }
            2 => {
                let n = varint(b, &mut p)? as usize;
                if p + n > b.len() {
                    return Err(tr!("V6 のファイルが壊れています", "The V6 file is broken", "V6 文件已损坏"));
                }
                f(field, 2, 0, &b[p..p + n])?;
                p += n;
            }
            5 => {
                p += 4;
            }
            _ => return Err(tr!("V6 のファイルが壊れています", "The V6 file is broken", "V6 文件已损坏")),
        }
    }
    Ok(())
}

struct Init<'a> {
    dims: Vec<usize>,
    dtype: u64,
    raw: &'a [u8],
    floats: &'a [u8],
    external: bool,
}

fn read_initializers<'a>(model: &'a [u8], want: &std::collections::HashSet<&str>) -> Result<std::collections::HashMap<String, Init<'a>>, String> {
    let mut graph: Option<&[u8]> = None;
    fields(model, |f, w, _, b| {
        if f == 7 && w == 2 {
            graph = Some(b);
        }
        Ok(())
    })?;
    let graph = graph.ok_or_else(|| tr!("V6 のファイルにモデルがありません", "There is no model in the V6 file", "V6 文件中没有模型"))?;
    let mut out = std::collections::HashMap::new();
    fields(graph, |f, w, _, b| {
        if f != 5 || w != 2 {
            return Ok(());
        }
        let mut it = Init { dims: vec![], dtype: 0, raw: &[], floats: &[], external: false };
        let mut name = "";
        fields(b, |f, w, v, s| {
            match (f, w) {
                (1, 0) => it.dims.push(v as usize),
                (1, 2) => {
                    let mut p = 0;
                    while p < s.len() {
                        it.dims.push(varint(s, &mut p)? as usize);
                    }
                }
                (2, 0) => it.dtype = v,
                (4, 2) => it.floats = s,
                (8, 2) => name = std::str::from_utf8(s).unwrap_or(""),
                (9, 2) => it.raw = s,
                (14, 0) => it.external = v == 1,
                _ => {}
            }
            Ok(())
        })?;
        if want.contains(name) {
            out.insert(name.to_string(), it);
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
fn floats_le(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

enum Data<'a> {
    Bytes(&'a [u8]),
    Owned(Vec<f32>),
}
impl Data<'_> {
    fn len(&self) -> usize {
        match self {
            Data::Bytes(b) => b.len() / 4,
            Data::Owned(v) => v.len(),
        }
    }
    fn get(&self, i: usize) -> f32 {
        match self {
            Data::Bytes(b) => f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]),
            Data::Owned(v) => v[i],
        }
    }
}

fn step(kind: u8, ins: &[&Data], p0: f32, p1: f32) -> Result<Vec<f32>, String> {
    let need = |n: usize| if ins.len() == n { Ok(()) } else { Err(tr!("雛形の計算 {kind} の入力の数が違います", "Template step {kind} has the wrong number of inputs", "模板计算 {kind} 的输入数量不对")) };
    match kind {
        // BatchNorm → mul = g / sqrt(var + eps), add = beta - mean * mul (float32, same as the cloud tool)
        1 | 2 => {
            need(4)?;
            let c = ins[0].len();
            if ins.iter().any(|d| d.len() != c) {
                return Err(tr!("BatchNorm の大きさが合いません", "BatchNorm has the wrong size", "BatchNorm 大小不符"));
            }
            Ok((0..c)
                .map(|i| {
                    let mul = ins[0].get(i) / (ins[3].get(i) + p0).sqrt();
                    if kind == 1 {
                        mul
                    } else {
                        ins[1].get(i) - ins[2].get(i) * mul
                    }
                })
                .collect())
        }
        // conv weight / bias times the layer scale of its output channel
        3 | 4 => {
            need(2)?;
            let co = ins[1].len();
            let n = ins[0].len();
            if co == 0 || n % co != 0 {
                return Err(tr!("layer scale の大きさが合いません", "layer scale has the wrong size", "layer scale 大小不符"));
            }
            let per = n / co;
            Ok((0..n).map(|i| ins[0].get(i) * ins[1].get(i / per)).collect())
        }
        // sigmoid(gate) * a + b
        6 => {
            need(1)?;
            let x = ins[0].get(0);
            Ok(vec![1.0f32 / (1.0f32 + (-x).exp()) * p0 + p1])
        }
        // c - x
        7 => {
            need(1)?;
            Ok(vec![p0 - ins[0].get(0)])
        }
        _ => Err(tr!("雛形の計算 {kind} を知りません", "Template step {kind} is unknown", "未知的模板计算 {kind}")),
    }
}

fn dcr(src: &Data, dims: &[usize], r: usize) -> Result<Vec<f32>, String> {
    let rr = r * r;
    let ch = *dims.first().ok_or_else(|| tr!("DepthToSpace の形がありません", "DepthToSpace has no shape", "DepthToSpace 没有形状"))?;
    if rr == 0 || ch % rr != 0 || src.len() % ch != 0 {
        return Err(tr!("DepthToSpace の大きさが合いません", "DepthToSpace has the wrong size", "DepthToSpace 大小不符"));
    }
    let c = ch / rr;
    let per = src.len() / ch;
    let mut out = Vec::with_capacity(src.len());
    for bb in 0..rr {
        for cc in 0..c {
            let o = cc * rr + bb;
            for k in 0..per {
                out.push(src.get(o * per + k));
            }
        }
    }
    Ok(out)
}

/// Writes `data` (in `shape`, row major) transposed so that output axis i is input axis perm[i].
fn write_transposed(w: &mut impl Write, data: &Data, shape: &[usize], perm: &[usize], buf: &mut Vec<u8>) -> Result<(), String> {
    let n: usize = shape.iter().product();
    if data.len() != n {
        return Err(tr!("重みの大きさが合いません（{} と {n}）", "The weights have the wrong size ({} and {n})", "权重大小不符（{} 与 {n}）", data.len()));
    }
    buf.clear();
    let identity = perm.iter().enumerate().all(|(i, &p)| i == p);
    if identity {
        match data {
            Data::Bytes(b) => return w.write_all(b).map_err(|e| e.to_string()),
            Data::Owned(v) => {
                for x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                return w.write_all(buf).map_err(|e| e.to_string());
            }
        }
    }
    let nd = shape.len();
    let mut stride = vec![1usize; nd];
    for i in (0..nd.saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    let oshape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let ostride: Vec<usize> = perm.iter().map(|&p| stride[p]).collect();
    let mut idx = vec![0usize; nd];
    let mut src = 0usize;
    buf.reserve(n * 4);
    for _ in 0..n {
        buf.extend_from_slice(&data.get(src).to_le_bytes());
        let mut a = nd;
        while a > 0 {
            a -= 1;
            idx[a] += 1;
            src += ostride[a];
            if idx[a] < oshape[a] {
                break;
            }
            src -= ostride[a] * oshape[a];
            idx[a] = 0;
        }
    }
    w.write_all(buf).map_err(|e| e.to_string())
}

/// Makes `out` from the user's V6 and the template. Returns a short note for the log.
pub fn make_gpu_model(onnx: &Path, template: &Path, out: &Path) -> Result<String, String> {
    PROGRESS.store(0, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    let tb = std::fs::read(template).map_err(|e| tr!("雛形を読めません: {e}", "Cannot read the template: {e}", "无法读取模板: {e}"))?;
    let t = parse_template(&tb)?;
    let map = Mapped::open(onnx)?;
    let want: std::collections::HashSet<&str> = t
        .values
        .iter()
        .filter_map(|v| match v {
            Value::Source { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let inits = read_initializers(map.bytes(), &want)?;
    PROGRESS.store(20, Ordering::Relaxed);
    let mut data: Vec<Data> = Vec::with_capacity(t.values.len());
    let mut dims_of: Vec<Vec<usize>> = Vec::with_capacity(t.values.len());
    for v in &t.values {
        match v {
            Value::Source { name, dims } => {
                let it = inits.get(name).ok_or_else(|| tr!("V6 に {name} がありません（V6 の版が違うかもしれません）", "V6 has no {name} (it may be another version of V6)", "V6 中没有 {name}（V6 版本可能不对）"))?;
                if it.external {
                    return Err(tr!("重みが別ファイルの V6 は読めません", "V6 with its weights in a separate file cannot be read", "无法读取权重在单独文件中的 V6"));
                }
                if it.dtype != 1 || &it.dims != dims {
                    return Err(tr!("V6 の {name} の形が違います（V6 の版が違うかもしれません）", "{name} in V6 has another shape (it may be another version of V6)", "V6 的 {name} 形状不对（V6 版本可能不对）"));
                }
                let n: usize = dims.iter().product();
                let d = if it.raw.len() == n * 4 {
                    Data::Bytes(it.raw)
                } else if it.floats.len() == n * 4 {
                    Data::Bytes(it.floats)
                } else {
                    return Err(tr!("V6 の {name} の大きさが違います", "{name} in V6 has the wrong size", "V6 的 {name} 大小不对"));
                };
                data.push(d);
                dims_of.push(dims.clone());
            }
            Value::Step { kind, inputs, p0, p1, r } => {
                // DepthToSpace CRD → DCR: new channel bb*c+cc is old channel cc*r*r+bb
                let v = if *kind == 5 {
                    dcr(&data[inputs[0]], &dims_of[inputs[0]], *r)?
                } else {
                    let ins: Vec<&Data> = inputs.iter().map(|&i| &data[i]).collect();
                    step(*kind, &ins, *p0, *p1)?
                };
                dims_of.push(if *kind == 5 || *kind == 3 { dims_of[inputs[0]].clone() } else { vec![v.len()] });
                data.push(Data::Owned(v));
            }
        }
    }
    let tmp = out.with_extension("tfl.part");
    let f = File::create(&tmp).map_err(|e| tr!("書き込めません: {e}", "Cannot write: {e}", "无法写入: {e}"))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut pos = 0u64;
    let mut sp = 0usize;
    let mut buf = Vec::new();
    let total = t.out_size.max(1);
    let result = (|| -> Result<(), String> {
        for h in &t.holes {
            let k = (h.off - pos) as usize;
            w.write_all(&t.skel[sp..sp + k]).map_err(|e| e.to_string())?;
            sp += k;
            write_transposed(&mut w, &data[h.value], &h.shape, &h.perm, &mut buf)?;
            pos = h.off + h.len;
            PROGRESS.store(20 + (980 * pos / total) as u32, Ordering::Relaxed);
        }
        w.write_all(&t.skel[sp..]).map_err(|e| e.to_string())?;
        let f = w.into_inner().map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
    if size != t.out_size {
        let _ = std::fs::remove_file(&tmp);
        return Err(tr!("書き出した大きさが合いません", "The written file has the wrong size", "写出的文件大小不符"));
    }
    std::fs::rename(&tmp, out).map_err(|e| e.to_string())?;
    PROGRESS.store(1000, Ordering::Relaxed);
    Ok(tr!("V6 を GPU 用に変換 {:.1}MB {:.1}秒", "V6 converted for the GPU {:.1} MB {:.1} s", "已将 V6 转换为 GPU 用 {:.1}MB {:.1}秒", size as f64 / 1e6, t0.elapsed().as_secs_f64()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_matches_simple_case() {
        // shape [2,3], perm [1,0] → [[0,3],[1,4],[2,5]]
        let v = Data::Owned((0..6).map(|x| x as f32).collect());
        let mut out = Vec::new();
        let mut buf = Vec::new();
        write_transposed(&mut out, &v, &[2, 3], &[1, 0], &mut buf).unwrap();
        let got = floats_le(&out);
        assert_eq!(got, vec![0., 3., 1., 4., 2., 5.]);
    }

    /// CCM_V6_ONNX, CCM_V6_TPL, CCM_V6_EXPECT: the cloud-made .tfl to compare with.
    #[test]
    #[ignore]
    fn converts_like_the_cloud_tool() {
        let (Ok(o), Ok(t), Ok(e)) = (std::env::var("CCM_V6_ONNX"), std::env::var("CCM_V6_TPL"), std::env::var("CCM_V6_EXPECT")) else { return };
        let out = std::env::temp_dir().join("ccm-v6-test.tfl");
        let note = make_gpu_model(Path::new(&o), Path::new(&t), &out).unwrap();
        eprintln!("{note}");
        let a = std::fs::read(&out).unwrap();
        let b = std::fs::read(&e).unwrap();
        assert_eq!(a.len(), b.len());
        let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        eprintln!("differing bytes: {diff}");
        assert!(diff <= 16, "{diff} bytes differ");
    }
}
