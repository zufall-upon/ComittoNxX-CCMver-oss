//! Runs the real ONNX Runtime path on the host.
//! CCM_ORT_LIB=/path/libonnxruntime.so CCM_MODEL_DIR=/path/models cargo test -- --ignored
use ccm_core::Engine;
use std::path::PathBuf;

#[test]
#[ignore]
fn colorize_with_onnx_runtime() {
    let lib = std::env::var("CCM_ORT_LIB").expect("CCM_ORT_LIB");
    let dir = PathBuf::from(std::env::var("CCM_MODEL_DIR").expect("CCM_MODEL_DIR"));
    let model = ccm_core::MODEL_FILES.iter().map(|f| dir.join(f)).find(|p| p.is_file()).expect("model");
    let engine = Engine::load(&lib, &model, None, &dir.join(ccm_core::NULL_TOKENS), ccm_core::RunConfig::default()).expect("load");
    // 900x1300 page: white paper with a black frame and a mid-gray block.
    let (w, h) = (900usize, 1300usize);
    let stride = w * 4 + 16; // padded rows on purpose
    let mut px = vec![255u8; stride * h];
    for y in 0..h {
        for x in 0..w {
            let v = if x < 20 || y < 20 || x >= w - 20 || y >= h - 20 { 0 } else if (300..600).contains(&x) && (400..800).contains(&y) { 128 } else { 255 };
            let o = y * stride + x * 4;
            px[o..o + 3].fill(v);
        }
    }
    let t = std::time::Instant::now();
    engine.colorize_rgba(&mut px, w, h, stride, None, ccm_core::Cancel::NONE).expect("colorize");
    eprintln!("colorize {}x{} took {:?}", w, h, t.elapsed());
    let o = 500 * stride + 450 * 4; // inside the gray block
    eprintln!("gray block pixel -> {:?}", &px[o..o + 4]);
    assert_eq!(px[o + 3], 255, "alpha kept");
    assert!(px[o] != px[o + 2] || std::env::var("CCM_EXPECT_GRAY").is_ok(), "expected some color");
    // padding bytes untouched
    assert!(px[w * 4..stride].iter().all(|&b| b == 255));
}
