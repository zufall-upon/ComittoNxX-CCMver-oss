//! LiteRT (Java API, CcmLiteRt.java) called back from Rust through JNI: the
//! heavy first half of RT-DETR runs there, on the GPU when it works.

use jni::objects::{GlobalRef, JClass, JFloatArray, JObject, JString, JValue};
use jni::{JNIEnv, JavaVM};
use std::sync::OnceLock;

struct Bridge {
    vm: JavaVM,
    class: GlobalRef,
}
static BRIDGE: OnceLock<Bridge> = OnceLock::new();

/// Called once from Java (any thread of the app's class loader) with CcmLiteRt.class.
pub fn init(env: &mut JNIEnv, class: &JClass) {
    if BRIDGE.get().is_some() {
        return;
    }
    if let (Ok(vm), Ok(class)) = (env.get_java_vm(), env.new_global_ref(class)) {
        let _ = BRIDGE.set(Bridge { vm, class });
    }
}

pub fn available() -> bool {
    BRIDGE.get().is_some()
}

fn exception(env: &mut JNIEnv) -> String {
    let Ok(t) = env.exception_occurred() else { return "Java exception".into() };
    let _ = env.exception_clear();
    if t.is_null() {
        return "Java error".into();
    }
    let s = env
        .call_method(&t, "toString", "()Ljava/lang/String;", &[])
        .and_then(|v| v.l())
        .ok()
        .and_then(|o| env.get_string(&JString::from(o)).ok().map(String::from));
    let _ = env.exception_clear();
    s.unwrap_or_else(|| "Java exception".into())
}

fn with_env<T>(f: impl FnOnce(&mut JNIEnv, &JClass) -> Result<T, String>) -> Result<T, String> {
    let b = BRIDGE.get().ok_or("LiteRT is not set up")?;
    let mut env = b.vm.attach_current_thread_permanently().map_err(|e| format!("JNI attach: {e}"))?;
    let class: &JClass = <&JClass>::from(b.class.as_obj());
    // Native threads stay attached, so the local references (page arrays) must be freed here.
    env.push_local_frame(64).map_err(|e| format!("JNI frame: {e}"))?;
    let mut r = f(&mut env, class);
    if env.exception_check().unwrap_or(false) {
        r = Err(exception(&mut env));
    }
    // SAFETY: nothing made in this frame is used after it is popped (results are copied out).
    unsafe {
        let _ = env.pop_local_frame(&JObject::null());
    }
    r
}

/// Why the last GPU open could not put the whole model on the GPU ("" if it could).
pub fn last_gpu_error() -> String {
    with_env(|env, class| match env.call_static_method(class, "lastGpuError", "()Ljava/lang/String;", &[]) {
        Ok(v) => {
            let o = v.l().map_err(|e| e.to_string())?;
            if o.is_null() {
                return Ok(String::new());
            }
            env.get_string(&JString::from(o)).map(String::from).map_err(|e| e.to_string())
        }
        Err(_) => Err(exception(env)),
    })
    .unwrap_or_default()
}

/// One LiteRT model (input: one float tensor; outputs: floats, largest first).
pub struct LiteRtModel {
    handle: i32,
    gpu: bool,
    /// On the GPU with the operators it cannot run left to the CPU.
    pub mixed: bool,
}

impl LiteRtModel {
    pub fn open(path: &std::path::Path, gpu: bool, threads: i32) -> Result<Self, String> {
        Self::open_with(path, gpu, threads, 0)
    }

    /// `precision` (GPU only): 0 FP16, 1 FP16 storage with FP32 math, 2 FP32.
    pub fn open_with(path: &std::path::Path, gpu: bool, threads: i32, precision: i32) -> Result<Self, String> {
        let path = path.to_string_lossy().to_string();
        let handle = with_env(|env, class| {
            let p = env.new_string(&path).map_err(|e| e.to_string())?;
            let v = env.call_static_method(class, "open", "(Ljava/lang/String;ZII)I", &[JValue::Object(&JObject::from(p)), JValue::Bool(gpu as u8), JValue::Int(threads), JValue::Int(precision)]);
            match v {
                Ok(v) => v.i().map_err(|e| e.to_string()),
                Err(_) => Err(exception(env)),
            }
        })?;
        let mixed = gpu
            && with_env(|env, class| match env.call_static_method(class, "lastMixed", "()Z", &[]) {
                Ok(v) => v.z().map_err(|e| e.to_string()),
                Err(_) => Err(exception(env)),
            })
            .unwrap_or(false);
        Ok(Self { handle, gpu, mixed })
    }
    pub fn run(&mut self, input: &[f32]) -> Result<Vec<f32>, String> {
        let h = self.handle;
        with_env(|env, class| {
            let arr = env.new_float_array(input.len() as i32).map_err(|e| e.to_string())?;
            env.set_float_array_region(&arr, 0, input).map_err(|e| e.to_string())?;
            let v = match env.call_static_method(class, "run", "(I[F)[F", &[JValue::Int(h), JValue::Object(&JObject::from(arr))]) {
                Ok(v) => v.l().map_err(|e| e.to_string())?,
                Err(_) => return Err(exception(env)),
            };
            let out = JFloatArray::from(v);
            let n = env.get_array_length(&out).map_err(|e| e.to_string())? as usize;
            let mut buf = vec![0f32; n];
            env.get_float_array_region(&out, 0, &mut buf).map_err(|e| e.to_string())?;
            Ok(buf)
        })
    }
    /// Several named inputs (all float); the named outputs joined in the given order.
    pub fn run_named(&mut self, inputs: &[(&str, &[f32])], outputs: &[&str]) -> Result<Vec<f32>, String> {
        let h = self.handle;
        with_env(|env, class| {
            let string = env.find_class("java/lang/String").map_err(|e| e.to_string())?;
            let names = env.new_object_array(inputs.len() as i32, &string, JObject::null()).map_err(|e| e.to_string())?;
            let floats = env.find_class("[F").map_err(|e| e.to_string())?;
            let arrays = env.new_object_array(inputs.len() as i32, &floats, JObject::null()).map_err(|e| e.to_string())?;
            for (i, (name, data)) in inputs.iter().enumerate() {
                let n = env.new_string(name).map_err(|e| e.to_string())?;
                env.set_object_array_element(&names, i as i32, n).map_err(|e| e.to_string())?;
                let a = env.new_float_array(data.len() as i32).map_err(|e| e.to_string())?;
                env.set_float_array_region(&a, 0, data).map_err(|e| e.to_string())?;
                env.set_object_array_element(&arrays, i as i32, a).map_err(|e| e.to_string())?;
            }
            let outs = env.new_object_array(outputs.len() as i32, &string, JObject::null()).map_err(|e| e.to_string())?;
            for (i, name) in outputs.iter().enumerate() {
                let n = env.new_string(name).map_err(|e| e.to_string())?;
                env.set_object_array_element(&outs, i as i32, n).map_err(|e| e.to_string())?;
            }
            let v = match env.call_static_method(
                class,
                "runNamed",
                "(I[Ljava/lang/String;[[F[Ljava/lang/String;)[F",
                &[JValue::Int(h), JValue::Object(&names), JValue::Object(&arrays), JValue::Object(&outs)],
            ) {
                Ok(v) => v.l().map_err(|e| e.to_string())?,
                Err(_) => return Err(exception(env)),
            };
            let out = JFloatArray::from(v);
            let n = env.get_array_length(&out).map_err(|e| e.to_string())? as usize;
            let mut buf = vec![0f32; n];
            env.get_float_array_region(&out, 0, &mut buf).map_err(|e| e.to_string())?;
            Ok(buf)
        })
    }

    pub fn on_gpu(&self) -> bool {
        self.gpu && !self.mixed
    }
}

// The Java side serialises every call on one model; the handle is only a number.
unsafe impl Send for LiteRtModel {}

impl Drop for LiteRtModel {
    fn drop(&mut self) {
        let h = self.handle;
        let _ = with_env(|env, class| {
            let _ = env.call_static_method(class, "close", "(I)V", &[JValue::Int(h)]);
            Ok(())
        });
    }
}

impl ccm_motion_ort::Encoder for LiteRtModel {
    fn run(&mut self, nhwc: &[f32]) -> Result<Vec<f32>, String> {
        LiteRtModel::run(self, nhwc)
    }
    fn label(&self) -> &str {
        match (self.gpu, self.mixed) {
            (true, false) => "litert-gpu",
            (true, true) => "litert-gpu+cpu",
            _ => "litert-cpu",
        }
    }
}
