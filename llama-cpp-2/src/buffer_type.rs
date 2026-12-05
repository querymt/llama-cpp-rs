//! Backend buffer types, as used by tensor buffer-type overrides.

use std::ffi::CStr;

/// A ggml backend buffer type, for example the CPU buffer type or a device's default buffer type.
///
/// Buffer types are static objects owned by their backend, so this handle is `Copy` and stays
/// valid for the lifetime of the process (for backends that are not unloaded).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferType {
    pub(crate) ptr: llama_cpp_sys_2::ggml_backend_buffer_type_t,
}

// SAFETY: a buffer type is an immutable descriptor owned by its backend; ggml hands it out
// as a process-wide static and never mutates it through this pointer.
unsafe impl Send for BufferType {}
// SAFETY: See above.
unsafe impl Sync for BufferType {}

impl BufferType {
    /// The name of this buffer type, as llama.cpp's `-ot` option spells it (for example `CPU`).
    #[must_use]
    pub fn name(&self) -> String {
        // SAFETY: `ptr` is a live buffer type, and its name is a NUL-terminated static string.
        unsafe { CStr::from_ptr(llama_cpp_sys_2::ggml_backend_buft_name(self.ptr)) }
            .to_string_lossy()
            .into_owned()
    }

    /// The CPU buffer type.
    #[must_use]
    pub fn cpu() -> Self {
        Self {
            // SAFETY: returns a static buffer type.
            ptr: unsafe { llama_cpp_sys_2::ggml_backend_cpu_buffer_type() },
        }
    }
}

/// Lists the buffer types llama.cpp offers for tensor overrides, as `(name, buffer type)`.
///
/// This is each backend device's default buffer type, named the way `-t`/`--override-tensor` in
/// llama.cpp's `common/arg.cpp` names them. The list is sorted by name and holds each name once,
/// so it is stable between calls. Call it after
/// [`LlamaBackend::init`](crate::llama_backend::LlamaBackend::init), which loads the backends.
///
/// ```
/// # use llama_cpp_2::llama_backend::LlamaBackend;
/// let _backend = LlamaBackend::init();
/// let names: Vec<String> = llama_cpp_2::buffer_types().into_iter().map(|(n, _)| n).collect();
/// assert!(names.iter().any(|n| n == "CPU"));
/// ```
#[must_use]
pub fn buffer_types() -> Vec<(String, BufferType)> {
    let mut list: Vec<(String, BufferType)> = Vec::new();
    // SAFETY: the device registry is initialised on first use; indices below the count are valid.
    let count = unsafe { llama_cpp_sys_2::ggml_backend_dev_count() };
    for i in 0..count {
        // SAFETY: `i < count`.
        let dev = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(i) };
        // SAFETY: `dev` is a valid device.
        let ptr = unsafe { llama_cpp_sys_2::ggml_backend_dev_buffer_type(dev) };
        if ptr.is_null() {
            continue;
        }
        let buft = BufferType { ptr };
        let name = buft.name();
        if !list.iter().any(|(n, _)| *n == name) {
            list.push((name, buft));
        }
    }
    list.sort_by(|a, b| a.0.cmp(&b.0));
    list
}

#[cfg(test)]
mod tests {
    use super::{buffer_types, BufferType};

    #[test]
    fn buft_override_buffer_types_contains_cpu() {
        let _ = crate::test_env::backend();
        let list = buffer_types();
        let cpu = list
            .iter()
            .find(|(name, _)| name == "CPU")
            .expect("CPU buffer type is always offered");
        assert_eq!(cpu.1.name(), "CPU");
        assert_eq!(BufferType::cpu().name(), "CPU");
    }
}
