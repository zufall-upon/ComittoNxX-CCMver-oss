//! Host check of the library flow used by the viewer: book switch, color page learned and left
//! alone, gray page colored with the learned reference, stats line.
//! lib_flow <model dir with libonnxruntime.so> <gray.rgba> <w> <h> <color.rgba> <w> <h>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let dir = std::path::PathBuf::from(&a[1]);
    std::env::set_current_dir(&dir).unwrap();
    ccm_core::set_model_dir(Some(dir.clone()), 4);
    let refs = std::env::temp_dir().join("ccm-flow-ref.bin");
    let _ = std::fs::remove_file(&refs);
    ccm_core::set_book(Some(refs.clone()));
    ccm_core::preload();
    println!("status: {}", ccm_core::status());
    let mut color = std::fs::read(&a[5]).unwrap();
    let before = color.clone();
    let r = ccm_core::colorize_rgba(&mut color, n(6), n(7), n(6) * 4, ccm_core::Cancel::NONE);
    println!("color page result {r} untouched {} learned {} changed {}", color == before, ccm_core::has_reference(), ccm_core::take_reference_changed());
    let mut gray = std::fs::read(&a[2]).unwrap();
    let r = ccm_core::colorize_rgba(&mut gray, n(3), n(4), n(3) * 4, ccm_core::Cancel::NONE);
    println!("gray page result {r}");
    println!("stats: {}", ccm_core::stats());
    println!("ref file saved: {}", refs.is_file());
    ccm_core::set_book(None);
    ccm_core::set_book(Some(refs.clone()));
    println!("reloaded from file: {}", ccm_core::has_reference());
}
