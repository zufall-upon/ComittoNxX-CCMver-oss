//! Crash notes for the separate trial process (`:ccmtrial`).
//!
//! A model that crashes inside ONNX Runtime, XNNPACK or a vendor NNAPI driver takes the trial
//! process down with it. The app then only knows *that* it crashed. To know *why*, the trial
//! writes each step to a file before taking it ([`stage`]), and a signal handler appends the
//! signal, the faulting address and a short backtrace (library + offset, symbol when exported)
//! to the same file before handing the signal on to the previous handler (debuggerd), so the
//! system tombstone is still written.
//!
//! The handler formats into a fixed buffer and only calls `write`, `sigaction`, `dladdr` and the
//! unwinder. The basic line is written and the old handler restored before the backtrace, so if
//! unwinding faults the old handler takes over.

use std::os::raw::{c_int, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

static FD: AtomicI32 = AtomicI32::new(-1);
static PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

const SIGNALS: [c_int; 5] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGABRT];
static mut OLD: [Option<libc::sigaction>; 5] = [None, None, None, None, None];
static mut INSTALLED: bool = false;

/// Starts notes for one trial: later [`stage`] lines and a crash go to `path` (appended).
pub fn begin(path: &str) {
    let c = match std::ffi::CString::new(path) {
        Ok(c) => c,
        Err(_) => return,
    };
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_WRONLY | libc::O_APPEND | libc::O_CREAT | libc::O_CLOEXEC, 0o600) };
    let old = FD.swap(fd, Ordering::SeqCst);
    if old >= 0 {
        unsafe { libc::close(old) };
    }
    *PATH.lock().unwrap_or_else(|e| e.into_inner()) = Some(PathBuf::from(path));
    install();
}

/// Ends the notes (the trial finished without crashing).
pub fn end() {
    let old = FD.swap(-1, Ordering::SeqCst);
    if old >= 0 {
        unsafe { libc::close(old) };
    }
    *PATH.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Notes the step about to be taken ("モデルを読み込む" …), so a crash shows where it happened.
pub fn stage(msg: &str) {
    let fd = FD.load(Ordering::SeqCst);
    if fd < 0 {
        return;
    }
    let line = format!("{msg}\n");
    unsafe { libc::write(fd, line.as_ptr() as *const c_void, line.len()) };
}

fn install() {
    unsafe {
        if INSTALLED {
            return;
        }
        INSTALLED = true;
        for (i, &sig) in SIGNALS.iter().enumerate() {
            let mut act: libc::sigaction = std::mem::zeroed();
            act.sa_sigaction = on_signal as *const () as usize;
            act.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut act.sa_mask);
            let mut old: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, &act, &mut old) == 0 {
                OLD[i] = Some(old);
            }
        }
    }
}

struct Buf {
    b: [u8; 3072],
    n: usize,
}

impl Buf {
    fn s(&mut self, s: &[u8]) {
        for &c in s {
            if self.n < self.b.len() {
                self.b[self.n] = c;
                self.n += 1;
            }
        }
    }
    fn dec(&mut self, mut v: i64) {
        if v < 0 {
            self.s(b"-");
            v = -v;
        }
        let mut d = [0u8; 20];
        let mut i = d.len();
        loop {
            i -= 1;
            d[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        let t = d;
        self.s(&t[i..]);
    }
    fn hex(&mut self, v: usize) {
        self.s(b"0x");
        let mut d = [0u8; 16];
        let mut i = d.len();
        let mut v = v;
        loop {
            i -= 1;
            d[i] = b"0123456789abcdef"[v & 15];
            v >>= 4;
            if v == 0 {
                break;
            }
        }
        let t = d;
        self.s(&t[i..]);
    }
    unsafe fn cstr(&mut self, p: *const libc::c_char, max: usize) {
        if p.is_null() {
            return;
        }
        let mut i = 0;
        while i < max {
            let c = *p.add(i) as u8;
            if c == 0 {
                break;
            }
            self.s(&[c]);
            i += 1;
        }
    }
    fn flush(&mut self, fd: c_int) {
        if self.n > 0 {
            unsafe { libc::write(fd, self.b.as_ptr() as *const c_void, self.n) };
        }
        self.n = 0;
    }
}

fn name(sig: c_int) -> &'static [u8] {
    match sig {
        libc::SIGSEGV => b"SIGSEGV",
        libc::SIGBUS => b"SIGBUS",
        libc::SIGILL => b"SIGILL",
        libc::SIGFPE => b"SIGFPE",
        libc::SIGABRT => b"SIGABRT",
        _ => b"?",
    }
}

#[repr(C)]
struct UnwindContext {
    _p: [u8; 0],
}
type UnwindTraceFn = extern "C" fn(*mut UnwindContext, *mut c_void) -> c_int;
extern "C" {
    fn _Unwind_Backtrace(trace: UnwindTraceFn, arg: *mut c_void) -> c_int;
    fn _Unwind_GetIP(ctx: *mut UnwindContext) -> usize;
}

struct Trace {
    pcs: [usize; 32],
    n: usize,
}

extern "C" fn trace_one(ctx: *mut UnwindContext, arg: *mut c_void) -> c_int {
    let t = unsafe { &mut *(arg as *mut Trace) };
    if t.n >= t.pcs.len() {
        return 5; // _URC_END_OF_STACK
    }
    t.pcs[t.n] = unsafe { _Unwind_GetIP(ctx) };
    t.n += 1;
    0 // _URC_NO_REASON
}

extern "C" fn on_signal(sig: c_int, info: *mut libc::siginfo_t, _uc: *mut c_void) {
    let fd = FD.load(Ordering::SeqCst);
    let idx = SIGNALS.iter().position(|&s| s == sig);
    // Hand later faults (including one while unwinding) to the previous handler.
    unsafe {
        if let Some(i) = idx {
            if let Some(old) = &OLD[i] {
                libc::sigaction(sig, old, std::ptr::null_mut());
            }
        }
    }
    if fd >= 0 {
        let mut b = Buf { b: [0; 3072], n: 0 };
        b.s(b"crash: ");
        b.s(name(sig));
        b.s(b" (");
        b.dec(sig as i64);
        b.s(b") code ");
        if !info.is_null() {
            unsafe {
                b.dec((*info).si_code as i64);
                b.s(b" addr ");
                b.hex((*info).si_addr() as usize);
            }
        }
        b.s(b"\n");
        b.flush(fd);
        let mut t = Trace { pcs: [0; 32], n: 0 };
        unsafe { _Unwind_Backtrace(trace_one, &mut t as *mut Trace as *mut c_void) };
        for i in 0..t.n {
            let pc = t.pcs[i];
            b.s(b"  #");
            b.dec(i as i64);
            b.s(b" pc ");
            unsafe {
                let mut di: libc::Dl_info = std::mem::zeroed();
                if pc > 0 && libc::dladdr(pc as *const c_void, &mut di) != 0 {
                    // file name only (the path holds the install directory)
                    let mut base = di.dli_fname;
                    if !base.is_null() {
                        let mut p = base;
                        while *p != 0 {
                            if *p as u8 == b'/' {
                                base = p.add(1);
                            }
                            p = p.add(1);
                        }
                    }
                    b.cstr(base, 80);
                    b.s(b"+");
                    b.hex(pc.wrapping_sub(di.dli_fbase as usize));
                    if !di.dli_sname.is_null() {
                        b.s(b" (");
                        b.cstr(di.dli_sname, 100);
                        b.s(b"+");
                        b.hex(pc.wrapping_sub(di.dli_saddr as usize));
                        b.s(b")");
                    }
                } else {
                    b.hex(pc);
                }
            }
            b.s(b"\n");
            b.flush(fd);
        }
    }
    // Returning re-runs the faulting instruction under the previous handler; abort() raises
    // again by itself. Anything else: raise it once more for the previous handler.
    if sig != libc::SIGSEGV && sig != libc::SIGBUS && sig != libc::SIGILL && sig != libc::SIGFPE && sig != libc::SIGABRT {
        unsafe { libc::raise(sig) };
    }
}
