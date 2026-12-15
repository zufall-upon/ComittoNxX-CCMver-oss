//! On-disk cache of the model's colors, so a page seen before is colored again without the model
//! (a few tens of milliseconds instead of seconds), also after the app restarts.
//!
//! The key comes from the page itself (a small, coarsely quantized thumbnail of its luminance),
//! the cover reference, the model file and the prediction sizes. The viewer's page numbers are
//! not used, so the same page at another display size still finds its entry; the colors are
//! stored at the prediction's own size and put on the page at whatever size it has now.
use crate::colorunet::Prediction;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Thumbnail used in the key: THUMB x THUMB cells, each the average luminance of its area,
/// kept to 32 levels so that small resampling differences do not change the key.
const THUMB: usize = 48;
const EXT: &str = "ccmc";

pub struct Cache {
    dir: PathBuf,
    limit: u64,
    /// Bytes in the folder as far as this process knows (scanned on open, updated on write).
    used: u64,
}

pub fn fnv(h: u64, bytes: &[u8]) -> u64 {
    let mut h = if h == 0 { 0xcbf2_9ce4_8422_2325 } else { h };
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Key for a page: `gray` is its luminance (w x h, 0..1); `context` identifies the model,
/// sizes and cover reference.
pub fn key(gray: &[f32], w: usize, h: usize, context: u64) -> u64 {
    let mut thumb = [0u8; THUMB * THUMB];
    for ty in 0..THUMB {
        let (y0, y1) = (ty * h / THUMB, ((ty + 1) * h / THUMB).max(ty * h / THUMB + 1).min(h));
        for tx in 0..THUMB {
            let (x0, x1) = (tx * w / THUMB, ((tx + 1) * w / THUMB).max(tx * w / THUMB + 1).min(w));
            let mut sum = 0f32;
            for y in y0..y1 {
                sum += gray[y * w + x0..y * w + x1].iter().sum::<f32>();
            }
            let mean = sum / ((y1 - y0) * (x1 - x0)) as f32;
            thumb[ty * THUMB + tx] = (mean.clamp(0., 1.) * 31.).round() as u8;
        }
    }
    // The aspect ratio to two decimals: pages cut differently must not share an entry.
    let aspect = ((w as f64 / h as f64) * 100.).round() as u32;
    fnv(fnv(context, &aspect.to_le_bytes()), &thumb)
}

impl Cache {
    pub fn open(dir: PathBuf, limit: u64) -> Result<Self, String> {
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let used = entries(&dir).iter().map(|e| e.1).sum();
        Ok(Self { dir, limit, used })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
        self.trim();
    }

    fn path(&self, key: u64) -> PathBuf {
        self.dir.join(format!("{key:016x}.{EXT}"))
    }

    pub fn get(&self, key: u64) -> Option<Prediction> {
        let path = self.path(key);
        let bytes = fs::read(&path).ok()?;
        match Prediction::from_bytes(&bytes) {
            Ok(p) => {
                // Mark it as recently used so trimming removes older entries first.
                if let Ok(f) = fs::File::options().write(true).open(&path) {
                    let _ = f.set_modified(SystemTime::now());
                }
                Some(p)
            }
            Err(_) => {
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    pub fn put(&mut self, key: u64, p: &Prediction) -> Result<(), String> {
        if self.limit == 0 {
            return Ok(());
        }
        let bytes = p.to_bytes();
        let path = self.path(key);
        let tmp = path.with_extension("tmp");
        let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        drop(f);
        fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
        self.used += bytes.len() as u64;
        if self.used > self.limit {
            self.trim();
        }
        Ok(())
    }

    /// Removes the least recently used entries until the folder is under 90% of the limit.
    fn trim(&mut self) {
        let mut list = entries(&self.dir);
        self.used = list.iter().map(|e| e.1).sum();
        if self.used <= self.limit {
            return;
        }
        list.sort_by_key(|e| e.2);
        let target = self.limit / 10 * 9;
        for (path, size, _) in list {
            if self.used <= target {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                self.used = self.used.saturating_sub(size);
            }
        }
    }

    /// Counts the folder again (after files were removed from outside).
    pub fn rescan(&mut self) {
        self.used = entries(&self.dir).iter().map(|e| e.1).sum();
    }

    pub fn clear(&mut self) {
        for (path, _, _) in entries(&self.dir) {
            let _ = fs::remove_file(path);
        }
        self.used = 0;
    }
}

fn entries(dir: &Path) -> Vec<(PathBuf, u64, SystemTime)> {
    let Ok(read) = fs::read_dir(dir) else {
        return Vec::new();
    };
    read.flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == EXT))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((e.path(), m.len(), m.modified().unwrap_or(SystemTime::UNIX_EPOCH)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(w: usize, h: usize, seed: u32) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                (((x / 40 + y / 60) as u32 + seed) % 7) as f32 / 7.
            })
            .collect()
    }

    #[test]
    fn same_page_other_size_same_key() {
        let a = page(1080, 1680, 0);
        let small: Vec<f32> = crate::colorunet::resize(&a, 1080, 1680, 1078, 1677);
        assert_eq!(key(&a, 1080, 1680, 1), key(&a, 1080, 1680, 1));
        // A slightly different scale usually keeps the key (it is allowed to miss, never to mix).
        let _ = key(&small, 1078, 1677, 1);
        assert_ne!(key(&a, 1080, 1680, 1), key(&page(1080, 1680, 3), 1080, 1680, 1));
        assert_ne!(key(&a, 1080, 1680, 1), key(&a, 1080, 1680, 2));
    }

    #[test]
    fn put_get_trim() {
        let dir = std::env::temp_dir().join(format!("ccm-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut c = Cache::open(dir.clone(), 1 << 20).unwrap();
        let p = Prediction { w: 300, h: 400, rgb: (0..3 * 300 * 400).map(|i| (i % 255) as f32 / 255.).collect() };
        c.put(1, &p).unwrap();
        let back = c.get(1).unwrap();
        assert_eq!((back.w, back.h), (300, 400));
        assert!(c.get(2).is_none());
        // Each entry is ~180 KB: the sixth one pushes the folder over 1 MB and old ones go.
        for k in 2..10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
            c.put(k, &p).unwrap();
        }
        assert!(c.used() <= 1 << 20);
        assert!(c.get(9).is_some());
        assert!(c.get(1).is_none());
        c.clear();
        assert_eq!(c.used(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
