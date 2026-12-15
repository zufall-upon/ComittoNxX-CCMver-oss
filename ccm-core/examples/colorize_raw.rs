//! Host check of the Android path on raw RGBA files (used for the comparison images).
//! colorize_raw <ort lib> <model> <null-tokens> <in.rgba> <w> <h> <out.rgba> <guided> <small>
//!              [<encoder> <reference.rgba> <rw> <rh>]
use ccm_core::{Engine, RunConfig, Sizes};
use std::path::Path;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let num = |i: usize| a[i].parse::<usize>().expect("number");
    let (w, h) = (num(5), num(6));
    let encoder = a.get(10).map(Path::new);
    // CCM_THREADS (default 4), CCM_XNNPACK=1, CCM_SPIN=1
    let env = |k: &str| std::env::var(k).ok();
    let config = RunConfig {
        threads: env("CCM_THREADS").and_then(|v| v.parse().ok()).unwrap_or(4),
        xnnpack: env("CCM_XNNPACK").is_some_and(|v| v == "1"),
        nnapi: false,
        spin: env("CCM_SPIN").is_some_and(|v| v == "1"),
    };
    let t = Instant::now();
    let mut engine = Engine::load(&a[1], Path::new(&a[2]), encoder, Path::new(&a[3]), config).expect("load");
    eprintln!("load_ms {} xnnpack {:?}", t.elapsed().as_millis(), engine.xnnpack);
    engine.sizes = Sizes { guided: num(8), small: num(9) };
    let reference = encoder.map(|_| {
        let rpx = std::fs::read(&a[11]).expect("reference");
        let (rw, rh) = (num(12), num(13));
        let t = Instant::now();
        let r = engine.reference_rgba(&rpx, rw, rh, rw * 4, ccm_core::Cancel::NONE).expect("encode");
        eprintln!("reference_ms {} brake {}", t.elapsed().as_millis(), r.brake);
        r
    });
    let mut px = std::fs::read(&a[4]).expect("input");
    // Warm-up run, then the timed one (the first run includes ORT's lazy allocations).
    let mut warm = px.clone();
    engine.colorize_rgba(&mut warm, w, h, w * 4, reference.as_ref(), ccm_core::Cancel::NONE).expect("colorize");
    let t = Instant::now();
    let timing = engine.colorize_rgba(&mut px, w, h, w * 4, reference.as_ref(), ccm_core::Cancel::NONE).expect("colorize");
    eprintln!("colorize_ms {} {:?}", t.elapsed().as_millis(), timing);
    std::fs::write(&a[7], px).expect("output");
}
