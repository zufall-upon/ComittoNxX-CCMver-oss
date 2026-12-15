//! Host check of the user's own colorizer (Manga Light Colorizer V6): the kind is found from
//! the file, the page is colored through the normal path (model, then the disk cache), and
//! the first result is written out for comparison with the Windows app's way.
//! v6_check <model dir (null-tokens.bin)> <v6_generator.onnx> <gray.rgba> <w> <h> <out.rgba>
//! (libonnxruntime.so on LD_LIBRARY_PATH)
use std::path::PathBuf;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (w, h) = (n(4), n(5));
    let model = PathBuf::from(&a[2]);
    println!("kind: {:?}", ccm_core::probe_model(&model));
    let cache = std::env::temp_dir().join("ccm-v6-check");
    let _ = std::fs::remove_dir_all(&cache);
    ccm_core::set_model_dir(Some(PathBuf::from(&a[1])), 4);
    ccm_core::set_user_model(Some(model));
    ccm_core::set_cache(Some(cache.clone()), 512);
    ccm_core::preload();
    println!("status: {}", ccm_core::status());
    let page = std::fs::read(&a[3]).unwrap();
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
    println!("model {r1} {ms1}ms, cache {r2} {ms2}ms, cache vs model: mean {:.3} max {max}", sum as f64 / first.len() as f64);
    std::fs::write(&a[6], &first).unwrap();
    println!("{}", ccm_core::recent_log());
}
