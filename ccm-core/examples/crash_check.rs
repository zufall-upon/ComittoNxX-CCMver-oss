//! Host check of the trial crash notes: writes a step, then crashes on purpose.
fn main() {
    let path = std::env::args().nth(1).expect("path");
    ccm_core::crash::begin(&path);
    ccm_core::crash::stage("1回動かす");
    unsafe {
        let p: *mut u32 = std::ptr::null_mut::<u32>().wrapping_add(0x10);
        std::ptr::write_volatile(p, 1);
    }
}
