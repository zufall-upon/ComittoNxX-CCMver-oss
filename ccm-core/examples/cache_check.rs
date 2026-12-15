//! Host check of the disk cache: the same page twice (model, then cache), the time of each and
//! how far the cached colors are from the model's.
//! cache_check <model dir with libonnxruntime.so> <gray.rgba> <w> <h>
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (w, h) = (n(3), n(4));
    let dir = std::path::PathBuf::from(&a[1]);
    std::env::set_current_dir(&dir).unwrap();
    let cache = std::env::temp_dir().join("ccm-cache-check");
    let _ = std::fs::remove_dir_all(&cache);
    ccm_core::set_model_dir(Some(dir.clone()), 4);
    ccm_core::set_cache(Some(cache.clone()), 512);
    ccm_core::preload();
    let page = std::fs::read(&a[2]).unwrap();
    let mut first = page.clone();
    let t = Instant::now();
    let r1 = ccm_core::colorize_rgba(&mut first, w, h, w * 4, ccm_core::Cancel::NONE);
    let ms1 = t.elapsed().as_millis();
    let mut second = page.clone();
    let t = Instant::now();
    let r2 = ccm_core::colorize_rgba(&mut second, w, h, w * 4, ccm_core::Cancel::NONE);
    let ms2 = t.elapsed().as_millis();
    let (mut max, mut sum) = (0i32, 0u64);
    for (x, y) in first.iter().zip(&second) {
        let d = (i32::from(*x) - i32::from(*y)).abs();
        max = max.max(d);
        sum += d as u64;
    }
    println!("model {r1} {ms1}ms, cache {r2} {ms2}ms, diff max {max} mean {:.3}", sum as f64 / first.len() as f64);
    std::fs::write(std::env::temp_dir().join("cc-first.rgba"), &first).unwrap();
    std::fs::write(std::env::temp_dir().join("cc-second.rgba"), &second).unwrap();
    println!("cache used {} KB", ccm_core::cache_used() / 1024);
    println!("stats: {}", ccm_core::stats());
    // Model unloaded (as right after a restart): the cache still colors the page.
    ccm_core::set_run_config(ccm_core::RunConfig { threads: 2, xnnpack: false, nnapi: false, spin: false });
    let mut third = page.clone();
    let t = Instant::now();
    let r3 = ccm_core::colorize_rgba(&mut third, w, h, w * 4, ccm_core::Cancel::NONE);
    println!("cache without model {r3} {}ms same {}", t.elapsed().as_millis(), third == second);
    println!("{}", ccm_core::recent_log());
    let _ = std::fs::remove_dir_all(&cache);
}
