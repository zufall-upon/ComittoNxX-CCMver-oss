//! Minimal ONNX Runtime C API binding, loaded at run time with dlopen.
//! Ported from ComiColorMate src/engine.rs (MIT) and cut down to CPU inference.
//! On Android, libonnxruntime.so comes from the onnxruntime-android AAR and sits next
//! to libccm_core.so in the APK, so it is opened by its bare file name.
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::Mutex;
use std::{mem, ptr};

pub type Handle = *mut c_void;

/// How ONNX Runtime runs the model. Changing it means loading the model again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunConfig {
    /// Intra-op threads (1..=8).
    pub threads: i32,
    /// Put an accelerating execution provider in front of the CPU one (XNNPACK, or NNAPI when
    /// `nnapi`).
    pub xnnpack: bool,
    /// The accelerator is Android NNAPI (GPU / NPU) instead of XNNPACK.
    pub nnapi: bool,
    /// Let idle ORT threads spin between ops (faster hand-offs, more battery).
    pub spin: bool,
    /// The page colorizer runs on the GPU (LiteRT, colorunet-gpu.tfl) where the page fits it;
    /// ONNX Runtime (as above) for the other pages.
    pub gpu: bool,
}
impl Default for RunConfig {
    fn default() -> Self {
        Self { threads: 4, xnnpack: false, nnapi: false, spin: false, gpu: false }
    }
}
type Status = Handle;
type Release = unsafe extern "C" fn(Handle);
type OutHandle = *mut Handle;
type SetInt = unsafe extern "C" fn(Handle, i32) -> Status;
type SetEntry = unsafe extern "C" fn(Handle, *const c_char, *const c_char) -> Status;
type MakeTensor =
    unsafe extern "C" fn(Handle, Handle, usize, *const i64, usize, i32, OutHandle) -> Status;
type Run = unsafe extern "C" fn(
    Handle,
    Handle,
    *const *const c_char,
    *const Handle,
    usize,
    *const *const c_char,
    usize,
    *mut Handle,
) -> Status;

extern "C" {
    fn dlopen(file: *const c_char, flags: i32) -> Handle;
    fn dlsym(module: Handle, name: *const c_char) -> *const c_void;
    fn dlclose(module: Handle) -> i32;
}
const RTLD_NOW: i32 = 2;

/// Message returned by a run that was stopped through [`Cancel`].
pub const CANCELED: &str = "canceled";

/// A cancel flag owned by the caller (ComittoNxX's `gCancel[index]`), read while a run is
/// prepared and checked between steps. `tag` is the cache index, so `terminate_active(tag)`
/// only stops runs started for that viewer.
#[derive(Clone, Copy)]
pub struct Cancel {
    flag: *const i32,
    pub tag: i32,
}
// The flag is an int that other threads write; it is only read here, with read_volatile.
unsafe impl Send for Cancel {}
unsafe impl Sync for Cancel {}
impl Cancel {
    pub const NONE: Cancel = Cancel { flag: ptr::null(), tag: -1 };
    /// # Safety
    /// `flag` must be null or stay valid for as long as this value is used.
    pub unsafe fn new(flag: *const i32, tag: i32) -> Self {
        Self { flag, tag }
    }
    pub fn is_set(&self) -> bool {
        !self.flag.is_null() && unsafe { ptr::read_volatile(self.flag) } != 0
    }
    pub fn check(&self) -> Result<(), String> {
        if self.is_set() {
            Err(CANCELED.into())
        } else {
            Ok(())
        }
    }
}

/// The run in progress, so another thread can stop it with RunOptionsSetTerminate.
struct Active {
    options: usize,
    set_terminate: usize,
    release_status: usize,
    tag: i32,
}
static ACTIVE: Mutex<Option<Active>> = Mutex::new(None);

/// Stops the ORT run in progress if it was started with `tag` (or any run when `tag` < 0).
/// Returns true if a run was told to stop. Safe to call from any thread.
pub fn terminate_active(tag: i32) -> bool {
    let guard = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        Some(a) if tag < 0 || a.tag == tag => {
            // The options handle stays valid while ACTIVE holds it: run() clears ACTIVE under
            // this lock before releasing the handle.
            let f: unsafe extern "C" fn(Handle) -> Status = unsafe { mem::transmute(a.set_terminate) };
            let status = unsafe { f(a.options as Handle) };
            if !status.is_null() {
                let release: Release = unsafe { mem::transmute(a.release_status) };
                unsafe { release(status) };
            }
            true
        }
        _ => false,
    }
}

struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0) };
    }
}

/// An ORT object released with its own release function when dropped.
pub struct Owned(pub Handle, Release);
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0) }
    }
}

#[repr(C)]
struct ApiBase {
    get_api: unsafe extern "C" fn(u32) -> *const *const c_void,
    version: unsafe extern "C" fn() -> *const c_char,
}

pub struct Api {
    slots: *const *const c_void,
    _library: Library,
}

// OrtApi is an append-only function-pointer table. Indices are offsetof(field)/sizeof(void*)
// from the official v1.22.1 header; GetApi(22) rejects an incompatible library.
macro_rules! ort {
    ($api:expr, $n:expr, $ty:ty) => {{
        mem::transmute::<*const c_void, $ty>(*$api.slots.add($n))
    }};
}

impl Api {
    /// `lib` is a bare file name ("libonnxruntime.so") or an absolute path.
    pub fn load(lib: &str) -> Result<Self, String> {
        let name = CString::new(lib).map_err(|e| e.to_string())?;
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(tr!("{lib} を読み込めません", "Cannot load {lib}", "无法加载 {lib}"));
        }
        let library = Library(handle);
        unsafe {
            let symbol = dlsym(library.0, c"OrtGetApiBase".as_ptr());
            if symbol.is_null() {
                return Err("OrtGetApiBase is missing".into());
            }
            let get_base = mem::transmute::<*const c_void, unsafe extern "C" fn() -> *const ApiBase>(
                symbol,
            );
            let base = get_base().as_ref().ok_or("Invalid ORT API base")?;
            let slots = (base.get_api)(22);
            if slots.is_null() {
                let v = CStr::from_ptr((base.version)()).to_string_lossy().into_owned();
                return Err(tr!("ONNX Runtime 1.22 以降が必要です（読み込んだのは {v}）", "ONNX Runtime 1.22 or later is needed (loaded {v})", "需要 ONNX Runtime 1.22 或更高版本（已加载 {v}）"));
            }
            Ok(Self {
                slots,
                _library: library,
            })
        }
    }
    unsafe fn check(&self, status: Status) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let get = ort!(self, 2, unsafe extern "C" fn(Handle) -> *const c_char);
        let s = get(status);
        let message = if s.is_null() {
            "ONNX Runtime error".into()
        } else {
            CStr::from_ptr(s).to_string_lossy().into_owned()
        };
        ort!(self, 93, Release)(status);
        Err(message)
    }
    pub fn env(&self) -> Result<Owned, String> {
        unsafe {
            let mut raw = ptr::null_mut();
            self.check(ort!(
                self,
                3,
                unsafe extern "C" fn(i32, *const c_char, OutHandle) -> Status
            )(3, c"ComiColorMate".as_ptr(), &mut raw))?;
            let env = Owned(raw, ort!(self, 92, Release));
            // DisableTelemetryEvents
            self.check(ort!(self, 6, unsafe extern "C" fn(Handle) -> Status)(env.0))?;
            Ok(env)
        }
    }
    pub fn memory(&self) -> Result<Owned, String> {
        unsafe {
            let mut raw = ptr::null_mut();
            self.check(ort!(
                self,
                69,
                unsafe extern "C" fn(i32, i32, OutHandle) -> Status
            )(1, 0, &mut raw))?;
            Ok(Owned(raw, ort!(self, 94, Release)))
        }
    }
    /// Session for `path`. CPU (MLAS) always; XNNPACK in front of it when asked and the library
    /// has it. The second value says what happened to XNNPACK (None when not asked).
    pub fn session(&self, env: &Owned, path: &Path, cfg: &RunConfig) -> Result<(Owned, Option<Result<(), String>>), String> {
        unsafe {
            let mut raw = ptr::null_mut();
            self.check(ort!(self, 10, unsafe extern "C" fn(OutHandle) -> Status)(&mut raw))?;
            let options = Owned(raw, ort!(self, 100, Release));
            let threads = cfg.threads.clamp(1, 8);
            self.check(ort!(self, 24, SetInt)(options.0, threads))?; // SetIntraOpNumThreads
            self.check(ort!(self, 25, SetInt)(options.0, 1))?; // SetInterOpNumThreads
            self.check(ort!(self, 23, SetInt)(options.0, 2))?; // ORT_ENABLE_EXTENDED
            // No CPU arena: the 1152px page needs several hundred MB at its peak, and an arena
            // would keep that memory for the whole session on a 4 GB tablet.
            self.check(ort!(self, 19, unsafe extern "C" fn(Handle) -> Status)(options.0))?; // DisableCpuMemArena
            let spin = if cfg.spin { c"1" } else { c"0" };
            self.check(ort!(self, 130, SetEntry)(options.0, c"session.intra_op.allow_spinning".as_ptr(), spin.as_ptr()))?;
            let xnnpack = if cfg.xnnpack && cfg.nnapi {
                let append = dlsym(self._library.0, c"OrtSessionOptionsAppendExecutionProvider_Nnapi".as_ptr());
                if append.is_null() {
                    Some(Err("NNAPI provider is unavailable".to_string()))
                } else {
                    // NNAPI_FLAG_USE_FP16 | NNAPI_FLAG_CPU_DISABLED (see ccm-motion-ort)
                    Some(self.check(mem::transmute::<*const c_void, unsafe extern "C" fn(Handle, u32) -> Status>(append)(options.0, 0x001 | 0x004)))
                }
            } else if cfg.xnnpack {
                let value = CString::new(threads.to_string()).map_err(|e| e.to_string())?;
                let keys = [c"intra_op_num_threads".as_ptr()];
                let values = [value.as_ptr()];
                // SessionOptionsAppendExecutionProvider
                Some(self.check(ort!(
                    self,
                    216,
                    unsafe extern "C" fn(Handle, *const c_char, *const *const c_char, *const *const c_char, usize) -> Status
                )(options.0, c"XNNPACK".as_ptr(), keys.as_ptr(), values.as_ptr(), 1)))
            } else {
                None
            };
            let model = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
            let mut session = ptr::null_mut();
            self.check(ort!(
                self,
                7,
                unsafe extern "C" fn(Handle, *const c_char, Handle, OutHandle) -> Status
            )(env.0, model.as_ptr(), options.0, &mut session))?;
            Ok((Owned(session, ort!(self, 95, Release)), xnnpack))
        }
    }
    /// The input names of a session (to tell which kind of colorizer a user's model is).
    pub fn input_names(&self, session: &Owned) -> Result<Vec<String>, String> {
        unsafe {
            let mut alloc = ptr::null_mut();
            // GetAllocatorWithDefaultOptions (not to be released)
            self.check(ort!(self, 78, unsafe extern "C" fn(OutHandle) -> Status)(&mut alloc))?;
            let mut count = 0usize;
            // SessionGetInputCount
            self.check(ort!(self, 30, unsafe extern "C" fn(Handle, *mut usize) -> Status)(session.0, &mut count))?;
            let mut names = Vec::with_capacity(count);
            for i in 0..count {
                let mut raw: *mut c_char = ptr::null_mut();
                // SessionGetInputName
                self.check(ort!(self, 36, unsafe extern "C" fn(Handle, usize, Handle, *mut *mut c_char) -> Status)(
                    session.0, i, alloc, &mut raw,
                ))?;
                if raw.is_null() {
                    continue;
                }
                names.push(CStr::from_ptr(raw).to_string_lossy().into_owned());
                // AllocatorFree
                self.check(ort!(self, 76, unsafe extern "C" fn(Handle, *mut c_void) -> Status)(alloc, raw.cast()))?;
            }
            Ok(names)
        }
    }
    fn tensor(&self, memory: &Owned, data: *mut f32, len: usize, shape: &[i64]) -> Result<Owned, String> {
        unsafe {
            let mut raw = ptr::null_mut();
            self.check(ort!(self, 49, MakeTensor)(
                memory.0,
                data.cast(),
                len * 4,
                shape.as_ptr(),
                shape.len(),
                1, // ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                &mut raw,
            ))?;
            Ok(Owned(raw, ort!(self, 96, Release)))
        }
    }
    pub fn run(
        &self,
        session: &Owned,
        memory: &Owned,
        inputs: &[(&CStr, &[i64], &[f32])],
        outputs: &mut [(&CStr, &[i64], &mut [f32])],
        cancel: Cancel,
    ) -> Result<(), String> {
        cancel.check()?;
        let mut keep = Vec::with_capacity(inputs.len() + outputs.len());
        let mut in_names = Vec::new();
        let mut out_names = Vec::new();
        let mut in_values = Vec::new();
        let mut out_values = Vec::new();
        for (name, shape, data) in inputs {
            // Run treats input OrtValues as const; the caller's slices outlive the call.
            let tensor = self.tensor(memory, data.as_ptr().cast_mut(), data.len(), shape)?;
            in_names.push(name.as_ptr());
            in_values.push(tensor.0);
            keep.push(tensor);
        }
        for (name, shape, data) in outputs.iter_mut() {
            let tensor = self.tensor(memory, data.as_mut_ptr(), data.len(), shape)?;
            out_names.push(name.as_ptr());
            out_values.push(tensor.0);
            keep.push(tensor);
        }
        unsafe {
            let mut raw = ptr::null_mut();
            self.check(ort!(self, 39, unsafe extern "C" fn(OutHandle) -> Status)(&mut raw))?; // CreateRunOptions
            let options = Owned(raw, ort!(self, 97, Release));
            let set_terminate = *self.slots.add(46); // RunOptionsSetTerminate
            let release_status = *self.slots.add(93); // ReleaseStatus
            *ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Active {
                options: options.0 as usize,
                set_terminate: set_terminate as usize,
                release_status: release_status as usize,
                tag: cancel.tag,
            });
            // A cancel that came before the run was registered is caught here.
            if cancel.is_set() {
                terminate_active(cancel.tag);
            }
            let result = self.check(ort!(self, 9, Run)(
                session.0,
                options.0,
                in_names.as_ptr(),
                in_values.as_ptr(),
                in_values.len(),
                out_names.as_ptr(),
                out_names.len(),
                out_values.as_mut_ptr(),
            ));
            *ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = None;
            drop(options);
            if result.is_err() && cancel.is_set() {
                return Err(CANCELED.into());
            }
            result
        }
    }
}
