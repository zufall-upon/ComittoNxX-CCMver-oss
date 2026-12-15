//! XNNPACK trial on the host: cargo run --release --example xnn_trial -- <model dir> <which>
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    for which in &args[2..] {
        let t = std::time::Instant::now();
        let answer = if which == "color" { ccm_core::xnn_trial_color(&dir, 4, 1152, 512, std::env::var("CCM_NNAPI").is_ok()) } else { ccm_core::motion::xnn_trial(&dir, which, 4, std::env::var("CCM_NNAPI").is_ok()) };
        println!("{which}: {answer} ({} ms)", t.elapsed().as_millis());
    }
}
