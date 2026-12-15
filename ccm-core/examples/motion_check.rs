//! Host check of the light motion: analyse a page (raw RGBA w h file) and write a few warped
//! frames. CCM_MOTION=1|2|3, CCM_MODEL_DIR=folder with the models, CCM_OUT=prefix,
//! CCM_MOTION_OPTS="x=0;sfx=0;…" (motion::Opts). Prints the resident memory too.
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (path, w, h): (&str, usize, usize) = (&args[1], args[2].parse().unwrap(), args[3].parse().unwrap());
    let px = std::fs::read(path).expect("page");
    let mode: i32 = std::env::var("CCM_MOTION").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let threads: i32 = std::env::var("CCM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let out = std::env::var("CCM_OUT").unwrap_or("/tmp/motion".into());
    let dir = std::env::var("CCM_MODEL_DIR").ok().map(std::path::PathBuf::from);
    ccm_core::motion::set_model_dir(dir);
    ccm_core::motion::set_options(&std::env::var("CCM_MOTION_OPTS").unwrap_or_default());
    let cache = std::path::PathBuf::from(format!("{out}-cache"));
    ccm_core::motion::configure(ccm_core::motion::Mode::from_i32(mode), threads, if std::env::var("CCM_XNNPACK").is_ok() { 7 } else { 0 }, Some(cache));
    let t0 = Instant::now();
    ccm_core::motion::submit(&px, w, h, w * 4, 0, 0);
    println!("submit {:.0}ms", t0.elapsed().as_secs_f64() * 1000.);
    let mut bmp = px.clone();
    loop {
        bmp.copy_from_slice(&px);
        let r = ccm_core::motion::draw(&mut bmp, w, h, w * 4, 0, 0, 0, 0, w, h, false, 0);
        if r != ccm_core::motion::DRAW_PENDING {
            println!("ready after {:.2}s code {r}", t0.elapsed().as_secs_f64());
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
        if t0.elapsed() > Duration::from_secs(120) {
            println!("timeout");
            break;
        }
    }
    println!("{}", ccm_core::motion::stats());
    let rss = |key: &str| {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with(key)).map(|l| l.split_whitespace().nth(1).unwrap_or("0").parse::<u64>().unwrap_or(0) / 1024))
            .unwrap_or(0)
    };
    println!("memory now {} MB, peak {} MB", rss("VmRSS:"), rss("VmHWM:"));
    let mut worst = 0f64;
    for (n, t) in [300i64, 700, 1000, 1400, 2100].iter().enumerate() {
        bmp.copy_from_slice(&px);
        let s = Instant::now();
        let r = ccm_core::motion::draw(&mut bmp, w, h, w * 4, 0, 0, 0, 0, w, h, false, *t);
        let ms = s.elapsed().as_secs_f64() * 1000.;
        worst = worst.max(ms);
        let changed = bmp.chunks_exact(4).zip(px.chunks_exact(4)).filter(|(a, b)| a != b).count();
        println!("t={t}ms code {r} draw {ms:.1}ms changed {changed}px");
        std::fs::write(format!("{out}-f{n}.rgba"), &bmp).unwrap();
    }
    println!("worst draw {worst:.1}ms");
    // The second pass (expressions, lettering) when switched on.
    while ccm_core::motion::stats().contains("解析待ち") && t0.elapsed() < Duration::from_secs(300) {
        std::thread::sleep(Duration::from_millis(100));
    }
    println!("all done after {:.2}s: {}", t0.elapsed().as_secs_f64(), ccm_core::motion::stats());
    println!("memory now {} MB, peak {} MB", rss("VmRSS:"), rss("VmHWM:"));
}
