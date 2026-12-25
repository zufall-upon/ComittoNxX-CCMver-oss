//! "Save as GIF" for the Android reader: the viewer hands over the page area of each frame it
//! draws while recording (about 6 seconds), and this module shrinks it to a longest side of
//! 800 px and writes a looping GIF. The encoder is the Windows app's (src/gif_record.rs of
//! ComiColorMate v0.4.0): one shared palette, after the first frame only the changed
//! rectangle with unchanged pixels transparent. Here each frame keeps its own delay, because
//! the reader draws when it can rather than at a fixed rate.

use std::sync::{Mutex, MutexGuard, OnceLock};

/// Seconds recorded and frames per second, as on Windows.
pub const SECONDS: u32 = 6;
pub const FPS: u32 = 12;
/// Longest side of the GIF.
pub const MAX_SIDE: usize = 800;
/// Frames kept at most (a little more than 6 s at 12 frames a second).
const MAX_FRAMES: usize = (SECONDS * FPS) as usize + 6;

/// Frames of one recording, RGB, all the same size, and when each was drawn (ms).
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub frames: Vec<Vec<u8>>,
    pub times: Vec<i64>,
}

fn rec() -> MutexGuard<'static, Option<Clip>> {
    static R: OnceLock<Mutex<Option<Clip>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts a new recording (drops any earlier one).
pub fn begin() {
    *rec() = Some(Clip { width: 0, height: 0, frames: Vec::new(), times: Vec::new() });
}

/// Drops the recording.
pub fn cancel() {
    *rec() = None;
}

/// Adds the area (x, y, w, h) of a bitmap (memory order R, G, B, A). With `rotated` the page
/// is drawn turned 90 degrees to the right in the bitmap (the reader held upright), and the
/// frame is turned back. Returns the number of frames so far, or -1 when the area changed
/// size (the page moved or was zoomed: the recording stops) or nothing is being recorded.
#[allow(clippy::too_many_arguments)]
pub fn add(px: &[u8], bw: usize, bh: usize, stride: usize, x: i32, y: i32, w: i32, h: i32, rotated: bool, t_ms: i64) -> i32 {
    let mut r = rec();
    let Some(clip) = r.as_mut() else { return -1 };
    // Clip the area to the bitmap.
    let x0 = x.max(0) as usize;
    let y0 = y.max(0) as usize;
    let x1 = ((x + w).max(0) as usize).min(bw);
    let y1 = ((y + h).max(0) as usize).min(bh);
    if x1 <= x0 || y1 <= y0 {
        return -1;
    }
    let (cw, ch) = (x1 - x0, y1 - y0);
    // Upright size and the bitmap offset of upright pixel (ux, uy).
    let (uw, uh) = if rotated { (ch, cw) } else { (cw, ch) };
    let at = |ux: usize, uy: usize| -> usize {
        let (bx, by) = if rotated { (x0 + cw - 1 - uy, y0 + ux) } else { (x0 + ux, y0 + uy) };
        by * stride + bx * 4
    };
    let scale = (MAX_SIDE as f64 / uw.max(uh).max(1) as f64).min(1.0);
    let (ow, oh) = (((uw as f64 * scale).round() as usize).max(1), ((uh as f64 * scale).round() as usize).max(1));
    if clip.frames.is_empty() {
        clip.width = ow;
        clip.height = oh;
    } else if clip.width != ow || clip.height != oh {
        return -1;
    }
    if clip.frames.len() >= MAX_FRAMES {
        return clip.frames.len() as i32;
    }
    let mut out = vec![0u8; ow * oh * 3];
    for oy in 0..oh {
        let (sy0, sy1) = (oy * uh / oh, ((oy + 1) * uh / oh).max(oy * uh / oh + 1).min(uh));
        for ox in 0..ow {
            let (sx0, sx1) = (ox * uw / ow, ((ox + 1) * uw / ow).max(ox * uw / ow + 1).min(uw));
            let mut sum = [0u32; 3];
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let i = at(sx, sy);
                    sum[0] += u32::from(px[i]);
                    sum[1] += u32::from(px[i + 1]);
                    sum[2] += u32::from(px[i + 2]);
                }
            }
            let n = ((sy1 - sy0) * (sx1 - sx0)).max(1) as u32;
            let o = (oy * ow + ox) * 3;
            for j in 0..3 {
                out[o + j] = (sum[j] / n) as u8;
            }
        }
    }
    clip.frames.push(out);
    clip.times.push(t_ms);
    clip.frames.len() as i32
}

/// Ends the recording and writes the GIF to `path`. Ok(false) when nothing moved (nothing
/// is written), Err when there is nothing to save or the file cannot be written.
pub fn finish(path: &std::path::Path) -> Result<bool, String> {
    let Some(clip) = rec().take() else { return Err(tr!("録画していません", "Nothing is being recorded", "没有在录制")) };
    if clip.frames.len() < 2 {
        return Err(tr!("コマが足りません", "Not enough frames", "帧数不足"));
    }
    if !moves(&clip) {
        return Ok(false);
    }
    let bytes = encode(&clip)?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(true)
}

/// Whether anything moved during the recording.
pub fn moves(clip: &Clip) -> bool {
    clip.frames.windows(2).any(|p| p[0].iter().zip(&p[1]).filter(|(a, b)| (i32::from(**a) - i32::from(**b)).abs() > 24).count() > 30)
}

/// Delay of frame `i` in hundredths of a second (from its draw time to the next one).
fn delay(clip: &Clip, i: usize) -> u16 {
    let fixed = (100 / FPS) as u16;
    match (clip.times.get(i), clip.times.get(i + 1)) {
        (Some(a), Some(b)) if b > a => (((b - a) as f64 / 10.).round() as u16).clamp(2, 50),
        _ => fixed,
    }
}

/// A looping GIF: one shared 255-color palette, and after the first frame only the changed
/// rectangle, with unchanged pixels transparent.
pub fn encode(clip: &Clip) -> Result<Vec<u8>, String> {
    let (w, h) = (clip.width, clip.height);
    if clip.frames.is_empty() || w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err("empty recording".into());
    }
    // Palette from pixels spread over every frame.
    let total = w * h * clip.frames.len();
    let step = (total / 400_000).max(1);
    let mut samples = Vec::with_capacity(total / step * 4 + 4);
    let mut k = 0;
    while k < total {
        let (f, p) = (k / (w * h), k % (w * h));
        let px = &clip.frames[f][p * 3..p * 3 + 3];
        samples.extend_from_slice(&[px[0], px[1], px[2], 255]);
        k += step;
    }
    let quant = color_quant::NeuQuant::new(10, 255, &samples);
    let mut palette = quant.color_map_rgb();
    palette.resize(256 * 3, 0);
    const CLEAR: u8 = 255;
    // 15-bit color to palette index, filled as colors appear.
    let mut table = vec![u16::MAX; 1 << 15];
    let mut index = |p: &[u8]| -> u8 {
        let key = ((p[0] as usize >> 3) << 10) | ((p[1] as usize >> 3) << 5) | (p[2] as usize >> 3);
        if table[key] == u16::MAX {
            let c = |v: u8| (v & 0xf8) | 4;
            table[key] = quant.index_of(&[c(p[0]), c(p[1]), c(p[2]), 255]) as u16;
        }
        table[key] as u8
    };
    let frames: Vec<Vec<u8>> = clip.frames.iter().map(|f| f.chunks_exact(3).map(&mut index).collect()).collect();

    let mut out = Vec::new();
    {
        let mut encoder = gif::Encoder::new(&mut out, w as u16, h as u16, &palette).map_err(|e| e.to_string())?;
        encoder.set_repeat(gif::Repeat::Infinite).map_err(|e| e.to_string())?;
        let mut shown = frames[0].clone();
        // (left, top, width, height, pixels, delay) waiting for its delay.
        type Pending = (usize, usize, usize, usize, Vec<u8>, u16);
        let mut pending: Option<Pending> = Some((0, 0, w, h, frames[0].clone(), delay(clip, 0)));
        let write = |e: &mut gif::Encoder<&mut Vec<u8>>, f: Pending, first: bool| {
            let (left, top, fw, fh, buffer, d) = f;
            let mut frame = gif::Frame {
                left: left as u16,
                top: top as u16,
                width: fw as u16,
                height: fh as u16,
                delay: d,
                dispose: gif::DisposalMethod::Keep,
                transparent: if first { None } else { Some(CLEAR) },
                ..gif::Frame::default()
            };
            frame.buffer = std::borrow::Cow::Owned(buffer);
            e.write_frame(&frame).map_err(|e| e.to_string())
        };
        let mut first = true;
        for (n, next) in frames.iter().enumerate().skip(1) {
            let d = delay(clip, n);
            let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
            for y in 0..h {
                for x in 0..w {
                    if next[y * w + x] != shown[y * w + x] {
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        x1 = x1.max(x + 1);
                        y1 = y1.max(y + 1);
                    }
                }
            }
            if x1 == 0 {
                // Nothing changed: the frame on screen stays longer.
                if let Some(p) = pending.as_mut() {
                    p.5 = p.5.saturating_add(d);
                }
                continue;
            }
            if let Some(p) = pending.take() {
                write(&mut encoder, p, first)?;
                first = false;
            }
            let (fw, fh) = (x1 - x0, y1 - y0);
            let mut buffer = Vec::with_capacity(fw * fh);
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    buffer.push(if next[i] == shown[i] { CLEAR } else { next[i] });
                }
            }
            for y in y0..y1 {
                shown[y * w + x0..y * w + x1].copy_from_slice(&next[y * w + x0..y * w + x1]);
            }
            pending = Some((x0, y0, fw, fh, buffer, d));
        }
        if let Some(p) = pending.take() {
            write(&mut encoder, p, first)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static L: Mutex<()> = Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn records_and_turns_back() {
        let _g = serial();
        // A 4×2 upright page drawn turned right in a 2×4 bitmap.
        let (bw, bh) = (2usize, 4usize);
        let mut px = vec![0u8; bw * bh * 4];
        // Upright pixel (3, 0) (top right) is at bitmap (bw-1-0, 3) = (1, 3).
        let i = (3 * bw + 1) * 4;
        px[i] = 200;
        begin();
        assert_eq!(add(&px, bw, bh, bw * 4, 0, 0, 2, 4, true, 0), 1);
        let r = rec();
        let c = r.as_ref().unwrap();
        assert_eq!((c.width, c.height), (4, 2));
        assert_eq!(c.frames[0][3 * 3], 200);
        drop(r);
        cancel();
    }

    #[test]
    fn writes_a_gif_only_when_something_moves() {
        let _g = serial();
        let (w, h) = (64usize, 48usize);
        let dir = std::env::temp_dir().join(format!("ccm-gif-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.gif");
        begin();
        for t in 0..10 {
            let mut px = vec![128u8; w * h * 4];
            for y in 10..30 {
                for x in (t * 3)..(t * 3 + 10) {
                    let i = (y * w + x) * 4;
                    px[i] = 255;
                    px[i + 1] = 0;
                }
            }
            assert!(add(&px, w, h, w * 4, 0, 0, w as i32, h as i32, false, t as i64 * 83) > 0);
        }
        assert_eq!(finish(&path), Ok(true));
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        begin();
        let px = vec![90u8; w * h * 4];
        for t in 0..5 {
            add(&px, w, h, w * 4, 0, 0, w as i32, h as i32, false, t * 83);
        }
        assert_eq!(finish(&dir.join("b.gif")), Ok(false));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
