//! Page classification ported from ComiColorMate src/scene.rs `inspect` (RGBA with a stride
//! instead of packed RGB). Decides whether a page is already in color (left alone, and a
//! source for the cover reference), blank, or a spread with one color half.

pub struct Scene {
    pub blank: bool,
    pub left_color: bool,
    pub right_color: bool,
    pub is_color: bool,
    pub reference_eligible: bool,
}

/// Samples up to 112x84 points of the page, keeping common tinted-paper scans monochrome.
pub fn inspect(px: &[u8], w: usize, h: usize, stride: usize) -> Option<Scene> {
    if w < 8 || h < 8 || stride < w * 4 || px.len() < stride * (h - 1) + w * 4 {
        return None;
    }
    let nx = w.min(112);
    let ny = h.min(84);
    let count = nx * ny;
    let mut positive = [0usize; 2];
    let mut totals = [0usize; 2];
    let mut strong = 0usize;
    let mut occupied = [false; 24];
    let mut edges = 0usize;
    let mut previous_row = vec![0u16; nx];
    for gy in 0..ny {
        let y = (gy * h + h / 2) / ny;
        let mut previous_luma = 0u16;
        for gx in 0..nx {
            let x = (gx * w + w / 2) / nx;
            let idx = y * stride + x * 4;
            let r = px[idx] as u16;
            let g = px[idx + 1] as u16;
            let b = px[idx + 2] as u16;
            let hi = r.max(g).max(b);
            let lo = r.min(g).min(b);
            let spread = hi - lo;
            let luma = (r * 54 + g * 183 + b * 19) / 256;
            if gx > 0 && luma.abs_diff(previous_luma) >= 18 {
                edges += 1;
            }
            if gy > 0 && luma.abs_diff(previous_row[gx]) >= 18 {
                edges += 1;
            }
            previous_luma = luma;
            previous_row[gx] = luma;
            let side = usize::from(gx >= nx / 2);
            totals[side] += 1;
            // Paper yellowing is near-neutral or bright muted warm; a sepia page stays as is.
            let warm_paper = r >= g && g >= b && spread * 100 < hi * 22;
            if hi >= 35 && spread >= 20 && spread * 100 >= hi * 13 && !warm_paper {
                positive[side] += 1;
                occupied[(gy * 4 / ny) * 6 + gx * 6 / nx] = true;
                if spread >= 43 {
                    strong += 1;
                }
            }
        }
    }
    let color_score = (positive[0] + positive[1]) as f32 / count as f32;
    let left_color = positive[0] * 100 >= totals[0] * 3;
    let right_color = positive[1] * 100 >= totals[1] * 3;
    let tiles = occupied.iter().filter(|&&v| v).count();
    let blank = edges * 250 < count && color_score < 0.01;
    let is_color = left_color || right_color;
    Some(Scene {
        blank,
        left_color,
        right_color,
        is_color,
        reference_eligible: is_color
            && color_score >= 0.065
            && strong * 100 >= count
            && tiles >= 4
            && edges * 150 >= count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut v = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let c = f(x, y);
                v[(y * w + x) * 4..(y * w + x) * 4 + 3].copy_from_slice(&c);
            }
        }
        v
    }

    #[test]
    fn gray_page_is_not_color() {
        let px = page(200, 300, |x, y| {
            let l = if (x / 7 + y / 5) % 3 == 0 { 20 } else { 230 };
            [l, l, l]
        });
        let s = inspect(&px, 200, 300, 800).unwrap();
        assert!(!s.is_color && !s.blank);
    }

    #[test]
    fn colorful_page_is_eligible() {
        let px = page(200, 300, |x, y| match (x / 9 + y / 7) % 4 {
            0 => [220, 40, 40],
            1 => [30, 160, 60],
            2 => [40, 60, 200],
            _ => [250, 250, 250],
        });
        let s = inspect(&px, 200, 300, 800).unwrap();
        assert!(s.is_color && s.reference_eligible);
    }

    #[test]
    fn white_page_is_blank() {
        let px = page(100, 100, |_, _| [250, 250, 250]);
        assert!(inspect(&px, 100, 100, 400).unwrap().blank);
    }

    #[test]
    fn spread_with_one_color_half() {
        let px = page(400, 300, |x, y| {
            if x < 200 {
                if (x / 9 + y / 7) % 2 == 0 { [220, 40, 40] } else { [30, 60, 200] }
            } else {
                let l = if (x / 7 + y / 5) % 3 == 0 { 20 } else { 230 };
                [l, l, l]
            }
        });
        let s = inspect(&px, 400, 300, 1600).unwrap();
        assert!(s.left_color && !s.right_color);
    }
}
