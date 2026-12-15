//! Host check: a page turn (cancel flag + ccm_cancel) stops an inference in progress quickly,
//! and the UI-side calls answer while it runs.
//! LD_LIBRARY_PATH=<ort lib dir> cancel_check <model dir> <page.rgba> <w> <h>
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

static FLAG: AtomicI32 = AtomicI32::new(0);

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    ccm_core::set_model_dir(Some(a[1].clone().into()), 4);
    let t = Instant::now();
    ccm_core::preload();
    println!("preload {}ms: {}", t.elapsed().as_millis(), ccm_core::status());
    let page = std::fs::read(&a[2]).unwrap();
    let run = move |px: &mut Vec<u8>| unsafe {
        ccm_core::ccm_colorize_rgba2(px.as_mut_ptr(), w as i32, h as i32, (w * 4) as i32, FLAG.as_ptr(), 0)
    };
    // Full run for reference.
    let mut px = page.clone();
    let t = Instant::now();
    println!("full run result {} in {}ms", run(&mut px), t.elapsed().as_millis());
    for delay in [50u64, 300, 700] {
        FLAG.store(0, Ordering::SeqCst);
        let mut px = page.clone();
        let worker = std::thread::spawn(move || {
            let t = Instant::now();
            let r = run(&mut px);
            (r, t.elapsed().as_millis(), px == page_ref())
        });
        std::thread::sleep(Duration::from_millis(delay));
        let ui = Instant::now();
        let line = ccm_core::stats();
        let ui_ms = ui.elapsed().as_micros();
        let c = Instant::now();
        FLAG.store(1, Ordering::SeqCst);
        let told = ccm_core::ccm_cancel(0);
        let (r, total, untouched) = worker.join().unwrap();
        println!(
            "cancel after {delay}ms: result {r} total {total}ms, stopped {}ms after cancel (told {told}), page untouched {untouched}; stats() took {ui_ms}us: {line}",
            c.elapsed().as_millis()
        );
    }
    println!("--- log ---\n{}", ccm_core::recent_log());
}

fn page_ref() -> Vec<u8> {
    let a: Vec<String> = std::env::args().collect();
    std::fs::read(&a[2]).unwrap()
}
