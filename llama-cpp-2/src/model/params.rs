//! A safe wrapper around `llama_model_params`.

use crate::buffer_type::BufferType;
use crate::context::params::LlamaContextParams;
use crate::model::params::kv_overrides::KvOverrides;
use crate::LlamaCppError;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::ptr::null;

pub mod kv_overrides;
#[cfg(feature = "common")]
mod moe_cache_fit;
#[cfg(feature = "common")]
pub use moe_cache_fit::{
    MoeCacheFitDraft, MoeCacheFitError, MoeCacheFitOptions, MoeCacheFitReport, MoeCacheKeep,
};

/// Result of [`LlamaModelParams::fit_params`], containing the fitted context size.
#[cfg(feature = "common")]
#[derive(Debug, Clone)]
pub struct FitResult {
    /// The context size after fitting (may have been reduced from the requested value).
    pub n_ctx: u32,
}

/// Error returned by [`LlamaModelParams::fit_params`].
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FitError {
    /// Could not find allocations that are projected to fit available memory.
    #[error("could not find allocations that fit available memory")]
    Failure,
    /// A hard error occurred during fitting (e.g. model not found at the specified path).
    #[error("hard error during parameter fitting")]
    Error,
}

#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_NONE: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_NONE as i8;
#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_LAYER: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_LAYER as i8;
#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_ROW: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_ROW as i8;
#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_TENSOR: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR as i8;

/// A rusty wrapper around `llama_split_mode`.
#[repr(i8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LlamaSplitMode {
    /// Single GPU
    None = LLAMA_SPLIT_MODE_NONE,
    /// Split layers and KV across GPUs
    Layer = LLAMA_SPLIT_MODE_LAYER,
    /// Split layers and KV across GPUs, use tensor parallelism if supported
    Row = LLAMA_SPLIT_MODE_ROW,
    /// Experimental tensor parallelism across GPUs
    Tensor = LLAMA_SPLIT_MODE_TENSOR,
}

/// An error that occurs when unknown split mode is encountered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaSplitModeParseError(pub i32);

/// Create a `LlamaSplitMode` from a `i32`.
///
/// # Errors
/// Returns `LlamaSplitModeParseError` if the value does not correspond to a valid `LlamaSplitMode`.
impl TryFrom<i32> for LlamaSplitMode {
    type Error = LlamaSplitModeParseError;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        let i8_value = value
            .try_into()
            .map_err(|_| LlamaSplitModeParseError(value))?;
        match i8_value {
            LLAMA_SPLIT_MODE_NONE => Ok(Self::None),
            LLAMA_SPLIT_MODE_LAYER => Ok(Self::Layer),
            LLAMA_SPLIT_MODE_ROW => Ok(Self::Row),
            LLAMA_SPLIT_MODE_TENSOR => Ok(Self::Tensor),
            _ => Err(LlamaSplitModeParseError(value)),
        }
    }
}

/// Create a `LlamaSplitMode` from a `u32`.
///
/// # Errors
/// Returns `LlamaSplitModeParseError` if the value does not correspond to a valid `LlamaSplitMode`.
impl TryFrom<u32> for LlamaSplitMode {
    type Error = LlamaSplitModeParseError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        let i8_value = value
            .try_into()
            .map_err(|_| LlamaSplitModeParseError(value.try_into().unwrap_or(i32::MAX)))?;
        match i8_value {
            LLAMA_SPLIT_MODE_NONE => Ok(Self::None),
            LLAMA_SPLIT_MODE_LAYER => Ok(Self::Layer),
            LLAMA_SPLIT_MODE_ROW => Ok(Self::Row),
            LLAMA_SPLIT_MODE_TENSOR => Ok(Self::Tensor),
            _ => Err(LlamaSplitModeParseError(
                value.try_into().unwrap_or(i32::MAX),
            )),
        }
    }
}

/// Create a `i32` from a `LlamaSplitMode`.
impl From<LlamaSplitMode> for i32 {
    fn from(value: LlamaSplitMode) -> Self {
        match value {
            LlamaSplitMode::None => LLAMA_SPLIT_MODE_NONE.into(),
            LlamaSplitMode::Layer => LLAMA_SPLIT_MODE_LAYER.into(),
            LlamaSplitMode::Row => LLAMA_SPLIT_MODE_ROW.into(),
            LlamaSplitMode::Tensor => LLAMA_SPLIT_MODE_TENSOR.into(),
        }
    }
}

/// Create a `u32` from a `LlamaSplitMode`.
impl From<LlamaSplitMode> for u32 {
    fn from(value: LlamaSplitMode) -> Self {
        match value {
            LlamaSplitMode::None => LLAMA_SPLIT_MODE_NONE as u32,
            LlamaSplitMode::Layer => LLAMA_SPLIT_MODE_LAYER as u32,
            LlamaSplitMode::Row => LLAMA_SPLIT_MODE_ROW as u32,
            LlamaSplitMode::Tensor => LLAMA_SPLIT_MODE_TENSOR as u32,
        }
    }
}

/// The default split mode is `Layer` in llama.cpp.
impl Default for LlamaSplitMode {
    fn default() -> Self {
        LlamaSplitMode::Layer
    }
}

/// The maximum number of devices supported.
///
/// The real maximum number of devices is the lesser one of this value and the value returned by
/// `llama_cpp_2::max_devices()`.
pub const LLAMA_CPP_MAX_DEVICES: usize = 16;

/// How llama.cpp reads the model file: a rusty wrapper around `llama_load_mode`
/// (`--load-mode` in llama.cpp).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum LlamaLoadMode {
    /// Let llama.cpp choose from the device capabilities (the default).
    #[default]
    Auto,
    /// No special loading mode: read the file into memory.
    None,
    /// Memory-map the model file.
    Mmap,
    /// Keep the model in RAM, so it is not swapped or compressed.
    Mlock,
    /// Memory-map the model file and keep it in RAM.
    MmapMlock,
    /// Use direct I/O if available.
    DirectIo,
}

impl From<LlamaLoadMode> for llama_cpp_sys_2::llama_load_mode {
    fn from(mode: LlamaLoadMode) -> Self {
        match mode {
            LlamaLoadMode::Auto => llama_cpp_sys_2::LLAMA_LOAD_MODE_AUTO,
            LlamaLoadMode::None => llama_cpp_sys_2::LLAMA_LOAD_MODE_NONE,
            LlamaLoadMode::Mmap => llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP,
            LlamaLoadMode::Mlock => llama_cpp_sys_2::LLAMA_LOAD_MODE_MLOCK,
            LlamaLoadMode::MmapMlock => llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK,
            LlamaLoadMode::DirectIo => llama_cpp_sys_2::LLAMA_LOAD_MODE_DIRECT_IO,
        }
    }
}

impl From<llama_cpp_sys_2::llama_load_mode> for LlamaLoadMode {
    fn from(mode: llama_cpp_sys_2::llama_load_mode) -> Self {
        match mode {
            llama_cpp_sys_2::LLAMA_LOAD_MODE_NONE => Self::None,
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP => Self::Mmap,
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MLOCK => Self::Mlock,
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK => Self::MmapMlock,
            llama_cpp_sys_2::LLAMA_LOAD_MODE_DIRECT_IO => Self::DirectIo,
            // `AUTO` and any mode a newer llama.cpp adds.
            _ => Self::Auto,
        }
    }
}

/// On-demand reading of tensors the model architecture marks (such as per-layer token
/// embeddings): a rusty wrapper around `llama_lazy_mode` (`--lazy-mode` in llama.cpp).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum LlamaLazyMode {
    /// Always read the whole tensor up front.
    Off,
    /// Lazy only for marked tensors larger than 4 GiB; needs mmap (the default).
    #[default]
    Auto,
    /// Read the rows of marked tensors on demand; needs mmap.
    On,
}

impl From<LlamaLazyMode> for llama_cpp_sys_2::llama_lazy_mode {
    fn from(mode: LlamaLazyMode) -> Self {
        match mode {
            LlamaLazyMode::Off => llama_cpp_sys_2::LLAMA_LAZY_MODE_OFF,
            LlamaLazyMode::Auto => llama_cpp_sys_2::LLAMA_LAZY_MODE_AUTO,
            LlamaLazyMode::On => llama_cpp_sys_2::LLAMA_LAZY_MODE_ON,
        }
    }
}

impl From<llama_cpp_sys_2::llama_lazy_mode> for LlamaLazyMode {
    fn from(mode: llama_cpp_sys_2::llama_lazy_mode) -> Self {
        match mode {
            llama_cpp_sys_2::LLAMA_LAZY_MODE_OFF => Self::Off,
            llama_cpp_sys_2::LLAMA_LAZY_MODE_ON => Self::On,
            _ => Self::Auto,
        }
    }
}

/// Error returned by [`LlamaModelParams::add_buft_override`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BuftOverrideError {
    /// The pattern contains a NUL byte.
    #[error("tensor override pattern contains a NUL byte")]
    NulInPattern,
    /// The pattern is not a valid regular expression for llama.cpp (`std::regex`, ECMAScript).
    #[error("{0}")]
    InvalidPattern(String),
    /// The buffer type list is full (`llama_max_tensor_buft_overrides`).
    #[error("too many tensor overrides, the maximum is {0}")]
    TooMany(usize),
}

/// An extra model measured together with the main one by [`LlamaModelParams::fit_params`], for
/// example the MTP draft context of a model with bundled MTP tensors.
///
/// The struct is `#[non_exhaustive]`: build it with [`FitExtraModel::new`] and the `with_*`
/// methods. The fields stay public for reading.
///
/// ```compile_fail
/// use llama_cpp_2::model::params::{FitExtraModel, LlamaModelParams};
/// use llama_cpp_2::context::params::LlamaContextParams;
///
/// let model_params = LlamaModelParams::default();
/// let context_params = LlamaContextParams::default();
/// // A struct literal does not compile; use `FitExtraModel::new`.
/// let _extra = FitExtraModel {
///     paths: &[],
///     shares_model: false,
///     shares_compute: false,
///     model_params: &model_params,
///     context_params: &context_params,
/// };
/// ```
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FitExtraModel<'a> {
    /// The files of the extra model. For an MTP context these are the main model's files.
    pub paths: &'a [&'a CStr],
    /// The weights are already counted in the main model (true for an MTP context).
    pub shares_model: bool,
    /// The extra model's context is created with the main context as its `ctx_other` (a draft
    /// created with [`LinkedContexts`](crate::context::linked::LinkedContexts)), so the two
    /// share compute buffers. The fit then counts the larger of the two compute buffers once
    /// instead of adding them. Sharing only happens when both contexts can share (upstream's
    /// `llama_get_compute_shareable`); otherwise the fit counts both.
    pub shares_compute: bool,
    /// Model params of the extra model.
    pub model_params: &'a LlamaModelParams,
    /// Context params of the extra model. They follow the main context.
    pub context_params: &'a LlamaContextParams,
}

#[cfg(feature = "common")]
impl<'a> FitExtraModel<'a> {
    /// An extra model that does not share the main model's weights or compute buffers.
    #[must_use]
    pub fn new(
        paths: &'a [&'a CStr],
        model_params: &'a LlamaModelParams,
        context_params: &'a LlamaContextParams,
    ) -> Self {
        Self {
            paths,
            shares_model: false,
            shares_compute: false,
            model_params,
            context_params,
        }
    }

    /// Set whether the weights are already counted in the main model (true for an MTP context).
    #[must_use]
    pub fn with_shares_model(mut self, shares_model: bool) -> Self {
        self.shares_model = shares_model;
        self
    }

    /// Set whether the extra context is created with the main context as its `ctx_other`, so
    /// that the two share compute buffers. Set it for a draft created with
    /// [`LinkedContexts`](crate::context::linked::LinkedContexts).
    #[must_use]
    pub fn with_shares_compute(mut self, shares_compute: bool) -> Self {
        self.shares_compute = shares_compute;
        self
    }
}

/// Combines the two independent `use_mmap`/`use_mlock` flags this crate's public
/// API exposes into the single `load_mode` enum llama.cpp now stores them as.
fn load_mode_from_flags(use_mmap: bool, use_mlock: bool) -> llama_cpp_sys_2::llama_load_mode {
    match (use_mmap, use_mlock) {
        (false, false) => llama_cpp_sys_2::LLAMA_LOAD_MODE_NONE,
        (true, false) => llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP,
        (false, true) => llama_cpp_sys_2::LLAMA_LOAD_MODE_MLOCK,
        (true, true) => llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK,
    }
}

/// A safe wrapper around `llama_model_params`.
#[allow(clippy::module_name_repetitions)]
pub struct LlamaModelParams {
    pub(crate) params: llama_cpp_sys_2::llama_model_params,
    kv_overrides: Vec<llama_cpp_sys_2::llama_model_kv_override>,
    buft_overrides: Vec<llama_cpp_sys_2::llama_model_tensor_buft_override>,
    /// Owned patterns of overrides added by [`LlamaModelParams::add_buft_override`]. The
    /// pointers in `buft_overrides` address these heap buffers, which do not move with `self`.
    buft_patterns: Vec<CString>,
    devices: Pin<Box<[llama_cpp_sys_2::ggml_backend_dev_t; LLAMA_CPP_MAX_DEVICES]>>,
    tensor_split: Vec<f32>,
    progress_callback: Option<Box<dyn FnMut(f32) -> bool>>,
}

impl Debug for LlamaModelParams {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaModelParams")
            .field("n_gpu_layers", &self.params.n_gpu_layers)
            .field("main_gpu", &self.params.main_gpu)
            .field("vocab_only", &self.params.vocab_only)
            .field("use_mmap", &self.use_mmap())
            .field("use_mlock", &self.use_mlock())
            .field("load_mode", &self.load_mode())
            .field("lazy_mode", &self.lazy_mode())
            .field("use_extra_bufts", &self.use_extra_bufts())
            .field("check_tensors", &self.check_tensors())
            .field("split_mode", &self.split_mode())
            .field("devices", &self.devices)
            .field("kv_overrides", &"vec of kv_overrides")
            .finish()
    }
}

impl LlamaModelParams {
    /// See [`KvOverrides`]
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// let params = Box::pin(LlamaModelParams::default());
    /// let kv_overrides = params.kv_overrides();
    /// let count = kv_overrides.into_iter().count();
    /// assert_eq!(count, 0);
    /// ```
    #[must_use]
    pub fn kv_overrides<'a>(&'a self) -> KvOverrides<'a> {
        KvOverrides::new(self)
    }

    /// Appends a key-value override to the model parameters. It must be pinned as this creates a self-referential struct.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::ffi::{CStr, CString};
    /// use std::pin::pin;
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// # use llama_cpp_2::model::params::kv_overrides::ParamOverrideValue;
    /// let mut params = pin!(LlamaModelParams::default());
    /// let key = CString::new("key").expect("CString::new failed");
    /// params.as_mut().append_kv_override(&key, ParamOverrideValue::Int(50));
    ///
    /// let kv_overrides = params.kv_overrides().into_iter().collect::<Vec<_>>();
    /// assert_eq!(kv_overrides.len(), 1);
    ///
    /// let (k, v) = &kv_overrides[0];
    /// assert_eq!(v, &ParamOverrideValue::Int(50));
    ///
    /// assert_eq!(k.to_bytes(), b"key", "expected key to be 'key', was {:?}", k);
    /// ```
    #[allow(clippy::missing_panics_doc)] // panics are just to enforce internal invariants, not user errors
    pub fn append_kv_override(
        mut self: Pin<&mut Self>,
        key: &CStr,
        value: kv_overrides::ParamOverrideValue,
    ) {
        let kv_override = self
            .kv_overrides
            .last_mut()
            .expect("kv_overrides did not have a next allocated");

        assert_eq!(kv_override.key[0], 0, "last kv_override was not empty");

        // There should be some way to do this without iterating over everything.
        for (i, &c) in key.to_bytes_with_nul().iter().enumerate() {
            kv_override.key[i] = c_char::try_from(c).expect("invalid character in key");
        }

        kv_override.tag = value.tag();
        kv_override.__bindgen_anon_1 = value.value();

        // set to null pointer for panic safety (as push may move the vector, invalidating the pointer)
        self.params.kv_overrides = null();

        // push the next one to ensure we maintain the iterator invariant of ending with a 0
        self.kv_overrides
            .push(llama_cpp_sys_2::llama_model_kv_override {
                key: [0; 128],
                tag: 0,
                __bindgen_anon_1: llama_cpp_sys_2::llama_model_kv_override__bindgen_ty_1 {
                    val_i64: 0,
                },
            });

        // set the pointer to the (potentially) new vector
        self.params.kv_overrides = self.kv_overrides.as_ptr();

        eprintln!("saved ptr: {:?}", self.params.kv_overrides);
    }
}

impl LlamaModelParams {
    /// Adds buffer type overides to move all mixture-of-experts layers to CPU.
    ///
    /// The pattern is llama.cpp's `LLM_FFN_EXPS_REGEX`, which also covers fused `gate_up`
    /// expert tensors.
    pub fn add_cpu_moe_override(self: Pin<&mut Self>) {
        self.add_cpu_buft_override(c"\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
    }

    /// Appends a buffer type override to the model parameters, to move layers matching pattern to CPU.
    /// It must be pinned as this creates a self-referential struct.
    pub fn add_cpu_buft_override(mut self: Pin<&mut Self>, key: &CStr) {
        let buft_override = self
            .buft_overrides
            .last_mut()
            .expect("buft_overrides did not have a next allocated");

        assert!(
            buft_override.pattern.is_null(),
            "last buft_override was not empty"
        );

        // There should be some way to do this without iterating over everything.
        for &c in key.to_bytes_with_nul().iter() {
            c_char::try_from(c).expect("invalid character in key");
        }

        buft_override.pattern = key.as_ptr();
        buft_override.buft = unsafe { llama_cpp_sys_2::ggml_backend_cpu_buffer_type() };

        // set to null pointer for panic safety (as push may move the vector, invalidating the pointer)
        self.params.tensor_buft_overrides = null();

        // push the next one to ensure we maintain the iterator invariant of ending with a 0
        self.buft_overrides
            .push(llama_cpp_sys_2::llama_model_tensor_buft_override {
                pattern: std::ptr::null(),
                buft: std::ptr::null_mut(),
            });

        // set the pointer to the (potentially) new vector
        self.params.tensor_buft_overrides = self.buft_overrides.as_ptr();
    }

    /// Appends a tensor buffer-type override: tensors whose name matches `pattern` are placed in
    /// `buft` (llama.cpp's `-ot <pattern>=<buffer type>`).
    ///
    /// The pattern is copied into the params, so the caller's string need not outlive them.
    /// Overrides are applied in the order they were added, and llama.cpp uses the first one
    /// whose pattern matches a tensor. Get the buffer types from [`crate::buffer_types`].
    ///
    /// # Errors
    ///
    /// Returns [`BuftOverrideError::InvalidPattern`] with the regex error message when llama.cpp
    /// (`std::regex`, ECMAScript syntax) cannot compile the pattern. The check needs the
    /// `common` feature; without it an invalid pattern fails when the model loads.
    pub fn add_buft_override(
        &mut self,
        pattern: &str,
        buft: BufferType,
    ) -> Result<(), BuftOverrideError> {
        let c_pattern = CString::new(pattern).map_err(|_| BuftOverrideError::NulInPattern)?;
        #[cfg(feature = "common")]
        {
            let mut error: *mut c_char = std::ptr::null_mut();
            // SAFETY: `c_pattern` is NUL-terminated; `error` receives an owned string or NULL.
            let valid = unsafe {
                llama_cpp_sys_2::llama_rs_regex_check(c_pattern.as_ptr(), &raw mut error)
            };
            if !valid {
                let message = if error.is_null() {
                    "invalid regular expression".to_owned()
                } else {
                    // SAFETY: a non-null `error` is a NUL-terminated string we own.
                    let message = unsafe { CStr::from_ptr(error) }
                        .to_string_lossy()
                        .into_owned();
                    // SAFETY: `error` came from `llama_rs_regex_check` and is freed once.
                    unsafe { llama_cpp_sys_2::llama_rs_string_free(error) };
                    message
                };
                return Err(BuftOverrideError::InvalidPattern(message));
            }
        }
        let max_buft = unsafe { llama_cpp_sys_2::llama_max_tensor_buft_overrides() };
        if self.buft_overrides.len() > max_buft {
            return Err(BuftOverrideError::TooMany(max_buft));
        }
        // The heap buffer of a `CString` does not move when the `CString` does.
        let ptr = c_pattern.as_ptr();
        self.buft_patterns.push(c_pattern);
        self.push_buft_override(ptr, buft.ptr);
        Ok(())
    }

    /// Writes `(pattern, buft)` into the terminator slot and appends a new terminator.
    fn push_buft_override(
        &mut self,
        pattern: *const c_char,
        buft: llama_cpp_sys_2::ggml_backend_buffer_type_t,
    ) {
        let slot = self
            .buft_overrides
            .last_mut()
            .expect("buft_overrides did not have a next allocated");
        assert!(slot.pattern.is_null(), "last buft_override was not empty");
        slot.pattern = pattern;
        slot.buft = buft;

        // set to null pointer for panic safety (as push may move the vector, invalidating the pointer)
        self.params.tensor_buft_overrides = null();
        self.buft_overrides
            .push(llama_cpp_sys_2::llama_model_tensor_buft_override {
                pattern: std::ptr::null(),
                buft: std::ptr::null_mut(),
            });
        self.params.tensor_buft_overrides = self.buft_overrides.as_ptr();
    }

    /// Returns the tensor-name patterns of the buffer-type overrides currently set on these
    /// parameters, in order.
    ///
    /// This is the read-only counterpart to [`add_cpu_buft_override`](Self::add_cpu_buft_override)
    /// and [`add_cpu_moe_override`](Self::add_cpu_moe_override). After
    /// [`fit_params`](Self::fit_params) it reflects the overrides the auto-fit chose — for example
    /// the routed-expert tensors (`blk.<N>.ffn_(up|down|gate_up|gate)_(ch|)exps`) a
    /// mixture-of-experts fit assigns to the CPU buffer type to make the model fit. Returns an empty
    /// vector when no overrides are set. The trailing null-terminator entry the override list
    /// carries is skipped; only entries with a non-null pattern are returned.
    #[must_use]
    pub fn tensor_buft_override_patterns(&self) -> Vec<String> {
        self.buft_overrides
            .iter()
            .filter(|o| !o.pattern.is_null())
            .map(|o| {
                // SAFETY: a non-null `pattern` is a NUL-terminated C string. For fit-produced
                // overrides it points into process-lifetime function-local `static` storage in
                // llama.cpp's `common/fit.cpp`, so it is always valid to read here. For overrides set
                // via `add_cpu_buft_override` the pointer is borrowed from the caller's `&CStr` with
                // no lifetime tie recorded on the params, so that setter's callers are responsible
                // for keeping the string alive at least as long as the params; every in-tree caller
                // passes a `'static` literal. In both cases the string outlives this `&self` borrow.
                unsafe { CStr::from_ptr(o.pattern) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    }
}

#[cfg(feature = "common")]
impl LlamaModelParams {
    /// Automatically fit model parameters to available device memory.
    ///
    /// Wraps llama.cpp's `common_fit_params` (libcommon), which determines optimal `n_gpu_layers`,
    /// `tensor_split`, and `tensor_buft_overrides` based on available VRAM. On success
    /// the model and context params are updated in place.
    ///
    /// # Requirements
    ///
    /// Per the C API docstring, only parameters that still hold their default value
    /// are modified. In practice this means:
    /// - `n_gpu_layers` must be at its default (`-1`). Do not call
    ///   [`with_n_gpu_layers`](Self::with_n_gpu_layers) before this.
    /// - Tensor overrides set before the call (for example with
    ///   [`add_buft_override`](Self::add_buft_override)) are kept, in front of the output, and
    ///   count as set by the user: the fit may still reduce the context size, but it fails with
    ///   [`FitError::Failure`] when it would have to move layers.
    /// - No tensor split may be set. A split from
    ///   [`with_tensor_split`](Self::with_tensor_split) is discarded and replaced by the fitted one.
    /// - `cparams.n_ctx` is only auto-selected if it is `0`; otherwise it is left alone.
    ///
    /// # Arguments
    ///
    /// - `paths` — every file of the model in load order (a split model's parts, plus any extra
    ///   shards). Must not be empty.
    /// - `extra` — an extra model measured together with this one, such as an MTP draft context.
    /// - `cparams` — context parameters; `n_ctx` may be modified (see above).
    /// - `margins` — memory margin per device in bytes. Must have at least
    ///   `llama_max_devices()` elements.
    /// - `n_ctx_min` — minimum context size to preserve when reducing memory usage.
    /// - `log_level` — minimum log level for fitting output; lower levels are routed
    ///   to the debug log.
    ///
    /// # Thread safety
    ///
    /// The underlying C call swaps the process-global llama logger for the duration of the fit.
    /// This function holds the crate's logger lock for that time, so fits and calls to
    /// [`send_logs_to_tracing`](crate::send_logs_to_tracing) or
    /// [`LlamaBackend::void_logs`](crate::llama_backend::LlamaBackend::void_logs) never overlap.
    /// A second caller waits for the fit to finish. Code that sets the logger through llama.cpp
    /// directly, outside this crate, is not covered.
    ///
    /// Log lines other threads write while a fit runs go through the fit's temporary callback.
    ///
    /// # Errors
    ///
    /// Returns [`FitError::Failure`] if no fitting allocation could be found, or
    /// [`FitError::Error`] on a hard error (an empty `paths`, or a model file that could not be
    /// read). On either error the tensor overrides set before the call are still in place.
    pub fn fit_params(
        mut self: Pin<&mut Self>,
        paths: &[&CStr],
        extra: Option<FitExtraModel<'_>>,
        cparams: &mut LlamaContextParams,
        margins: &mut [usize],
        n_ctx_min: u32,
        log_level: llama_cpp_sys_2::ggml_log_level,
    ) -> Result<FitResult, FitError> {
        if paths.is_empty() {
            return Err(FitError::Error);
        }
        let max_devices = unsafe { llama_cpp_sys_2::llama_max_devices() };
        let max_buft = unsafe { llama_cpp_sys_2::llama_max_tensor_buft_overrides() };

        // The overrides the caller set, without the terminator.
        let preset: Vec<llama_cpp_sys_2::llama_model_tensor_buft_override> = self
            .buft_overrides
            .iter()
            .filter(|o| !o.pattern.is_null())
            .copied()
            .collect();
        if preset.len() > max_buft {
            return Err(FitError::Error);
        }

        // Allocate tensor_split output buffer.
        self.tensor_split.clear();
        self.tensor_split.resize(max_devices, 0.0);

        // Output buffer for the overrides (null-terminated). The preset entries go first, which is
        // how upstream lays out user-set overrides: fit sees them and writes after them.
        let terminator = llama_cpp_sys_2::llama_model_tensor_buft_override {
            pattern: std::ptr::null(),
            buft: std::ptr::null_mut(),
        };
        let mut output = vec![terminator; max_buft + 1];
        output[..preset.len()].copy_from_slice(&preset);
        self.buft_overrides = output;

        self.params.tensor_split = null::<f32>();
        self.params.tensor_buft_overrides = if preset.is_empty() {
            null()
        } else {
            self.buft_overrides.as_ptr()
        };

        let path_ptrs: Vec<*const c_char> = paths.iter().map(|p| p.as_ptr()).collect();
        let extra_paths: Vec<*const c_char> = extra
            .as_ref()
            .map_or_else(Vec::new, |e| e.paths.iter().map(|p| p.as_ptr()).collect());
        let extra_raw = extra.as_ref().map(|e| llama_cpp_sys_2::llama_rs_fit_extra {
            paths: extra_paths.as_ptr(),
            n_paths: extra_paths.len(),
            shares_model: e.shares_model,
            shares_compute: e.shares_compute,
            mparams: e.model_params.params,
            cparams: e.context_params.context_params,
        });

        let _logger = crate::lock_logger();
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_fit_params(
                path_ptrs.as_ptr(),
                path_ptrs.len(),
                &raw mut self.params,
                &raw mut cparams.context_params,
                self.tensor_split.as_mut_ptr(),
                self.buft_overrides.as_mut_ptr(),
                margins.as_mut_ptr(),
                n_ctx_min,
                extra_raw
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                log_level,
            )
        };

        // llama_rs_fit_params returns common_params_fit_status: 0 = success, 1 = failure, 2 = error.
        if status != 0 {
            // Keep only what the caller set, so the params stay usable for an unfitted load.
            let mut restored = preset.clone();
            restored.push(terminator);
            self.buft_overrides = restored;
            self.params.tensor_buft_overrides = if preset.is_empty() {
                null()
            } else {
                self.buft_overrides.as_ptr()
            };
            self.params.tensor_split = null::<f32>();
            return Err(if status == 1 {
                FitError::Failure
            } else {
                FitError::Error
            });
        }

        // Wire the owned buffers into the raw params.
        self.params.tensor_split = self.tensor_split.as_ptr();
        self.params.tensor_buft_overrides = self.buft_overrides.as_ptr();

        Ok(FitResult {
            n_ctx: cparams.context_params.n_ctx,
        })
    }
}

impl LlamaModelParams {
    /// Get the number of layers to offload to the GPU.
    #[must_use]
    pub fn n_gpu_layers(&self) -> i32 {
        self.params.n_gpu_layers
    }

    /// The GPU that is used for scratch and small tensors
    #[must_use]
    pub fn main_gpu(&self) -> i32 {
        self.params.main_gpu
    }

    /// only load the vocabulary, no weights
    #[must_use]
    pub fn vocab_only(&self) -> bool {
        self.params.vocab_only
    }

    /// use mmap if possible
    ///
    /// `use_mmap`/`use_mlock` were replaced by a single `load_mode` enum
    /// (`args: refactor mlock/mmap/directio into load-mode`, #20834); this
    /// getter decodes the combined mode back into the two independent flags
    /// this crate's public API still exposes.
    #[must_use]
    pub fn use_mmap(&self) -> bool {
        // `LLAMA_LOAD_MODE_AUTO` generally translates to `use_mmap`. Use
        // [`load_mode`](Self::load_mode) to read the mode itself.
        matches!(
            self.params.load_mode,
            llama_cpp_sys_2::LLAMA_LOAD_MODE_AUTO
                | llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP
                | llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK
        )
    }

    /// force system to keep model in RAM
    #[must_use]
    pub fn use_mlock(&self) -> bool {
        matches!(
            self.params.load_mode,
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MLOCK | llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK
        )
    }

    /// The load mode (llama.cpp's `--load-mode`).
    ///
    /// ```
    /// # use llama_cpp_2::model::params::{LlamaLoadMode, LlamaModelParams};
    /// assert_eq!(LlamaModelParams::default().load_mode(), LlamaLoadMode::Auto);
    /// ```
    #[must_use]
    pub fn load_mode(&self) -> LlamaLoadMode {
        self.params.load_mode.into()
    }

    /// Sets the load mode. [`with_use_mmap`](Self::with_use_mmap) and
    /// [`with_use_mlock`](Self::with_use_mlock) keep working on top of it.
    #[must_use]
    pub fn with_load_mode(mut self, load_mode: LlamaLoadMode) -> Self {
        self.params.load_mode = load_mode.into();
        self
    }

    /// The lazy mode (llama.cpp's `--lazy-mode`).
    #[must_use]
    pub fn lazy_mode(&self) -> LlamaLazyMode {
        self.params.lazy_mode.into()
    }

    /// Sets the lazy mode: on-demand reading of tensors the model architecture marks.
    /// `On` and `Auto` need a memory-mapped load mode.
    #[must_use]
    pub fn with_lazy_mode(mut self, lazy_mode: LlamaLazyMode) -> Self {
        self.params.lazy_mode = lazy_mode.into();
        self
    }

    /// Whether the host buffer type is bypassed (llama.cpp's `--no-host`).
    ///
    /// With it, host weights are not placed in pinned (page-locked) memory, so uploads to a
    /// device are slower. Off by default.
    ///
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// assert!(!LlamaModelParams::default().no_host());
    /// ```
    #[must_use]
    pub fn no_host(&self) -> bool {
        self.params.no_host
    }

    /// Sets whether the host buffer type is bypassed (llama.cpp's `--no-host`).
    #[must_use]
    pub fn with_no_host(mut self, no_host: bool) -> Self {
        self.params.no_host = no_host;
        self
    }

    /// Whether extra buffer types are used (llama.cpp's inverse of `--no-extra-bufts`).
    ///
    /// Extra buffer types let llama.cpp repack weights for faster CPU kernels. On by default.
    /// Repacked weights cannot be read back, so the `MoE` cache does not cache their layers.
    ///
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// assert!(LlamaModelParams::default().use_extra_bufts());
    /// ```
    #[must_use]
    pub fn use_extra_bufts(&self) -> bool {
        self.params.use_extra_bufts
    }

    /// Sets whether extra buffer types are used (used for weight repacking).
    ///
    /// Repacked weights cannot be read back, so the `MoE` cache does not cache their layers.
    /// Turn this off for a model whose experts should be cached.
    ///
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// let params = LlamaModelParams::default().with_use_extra_bufts(false);
    /// assert!(!params.use_extra_bufts());
    /// ```
    #[must_use]
    pub fn with_use_extra_bufts(mut self, use_extra_bufts: bool) -> Self {
        self.params.use_extra_bufts = use_extra_bufts;
        self
    }

    /// Whether the tensor data is validated when the model loads (llama.cpp's
    /// `--check-tensors`). Off by default; turning it on makes the load slower.
    ///
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// assert!(!LlamaModelParams::default().check_tensors());
    /// ```
    #[must_use]
    pub fn check_tensors(&self) -> bool {
        self.params.check_tensors
    }

    /// Sets whether the tensor data is validated when the model loads (llama.cpp's
    /// `--check-tensors`). A model with invalid tensor data then fails to load.
    ///
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// let params = LlamaModelParams::default().with_check_tensors(true);
    /// assert!(params.check_tensors());
    /// ```
    #[must_use]
    pub fn with_check_tensors(mut self, check_tensors: bool) -> Self {
        self.params.check_tensors = check_tensors;
        self
    }

    /// get the split mode
    ///
    /// # Errors
    /// Returns `LlamaSplitModeParseError` if the unknown split mode is encountered.
    pub fn split_mode(&self) -> Result<LlamaSplitMode, LlamaSplitModeParseError> {
        LlamaSplitMode::try_from(self.params.split_mode)
    }

    /// get the devices
    #[must_use]
    pub fn devices(&self) -> Vec<usize> {
        let mut backend_devices = Vec::new();
        for i in 0..unsafe { llama_cpp_sys_2::ggml_backend_dev_count() } {
            let dev = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(i) };
            backend_devices.push(dev);
        }
        let mut devices = Vec::new();
        for &dev in self.devices.iter() {
            if dev.is_null() {
                break;
            }
            if let Some((index, _)) = backend_devices
                .iter()
                .enumerate()
                .find(|&(_i, &d)| d == dev)
            {
                devices.push(index);
            }
        }
        devices
    }

    /// sets the number of gpu layers to offload to the GPU.
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// let params = LlamaModelParams::default();
    /// let params = params.with_n_gpu_layers(1);
    /// assert_eq!(params.n_gpu_layers(), 1);
    /// ```
    #[must_use]
    pub fn with_n_gpu_layers(mut self, n_gpu_layers: u32) -> Self {
        // The only way this conversion can fail is if u32 overflows the i32 - in which case we set
        // to MAX
        let n_gpu_layers = i32::try_from(n_gpu_layers).unwrap_or(i32::MAX);
        self.params.n_gpu_layers = n_gpu_layers;
        self
    }

    /// sets the main GPU
    ///
    /// To enable this option, you must set `split_mode` to `LlamaSplitMode::None` to enable single GPU mode.
    #[must_use]
    pub fn with_main_gpu(mut self, main_gpu: i32) -> Self {
        self.params.main_gpu = main_gpu;
        self
    }

    /// sets `vocab_only`
    #[must_use]
    pub fn with_vocab_only(mut self, vocab_only: bool) -> Self {
        self.params.vocab_only = vocab_only;
        self
    }

    /// sets `use_mmap`
    #[must_use]
    pub fn with_use_mmap(mut self, use_mmap: bool) -> Self {
        self.params.load_mode = load_mode_from_flags(use_mmap, self.use_mlock());
        self
    }

    /// sets `use_mlock`
    #[must_use]
    pub fn with_use_mlock(mut self, use_mlock: bool) -> Self {
        self.params.load_mode = load_mode_from_flags(self.use_mmap(), use_mlock);
        self
    }

    /// sets `split_mode`
    #[must_use]
    pub fn with_split_mode(mut self, split_mode: LlamaSplitMode) -> Self {
        self.params.split_mode = split_mode.into();
        self
    }

    /// Sets each device's share of the model, parallel to
    /// [`with_devices`](Self::with_devices).
    ///
    /// Shares are relative, so they need not sum to one. An empty slice clears the split and
    /// restores llama.cpp's default, which distributes in proportion to free memory. The
    /// slice is padded with zeroes to `llama_max_devices()`, as the C API requires.
    ///
    /// The pointer handed to llama.cpp addresses the `Vec`'s heap buffer, not this struct, so
    /// it survives the moves that builder chaining performs.
    ///
    /// # Errors
    /// Returns `LlamaCppError::MaxDevicesExceeded` if `split` is longer than
    /// `llama_max_devices()`.
    pub fn with_tensor_split(mut self, split: &[f32]) -> Result<Self, LlamaCppError> {
        if split.is_empty() {
            self.tensor_split.clear();
            self.params.tensor_split = null::<f32>();
            return Ok(self);
        }
        let max_devices = crate::max_devices();
        if split.len() > max_devices {
            return Err(LlamaCppError::MaxDevicesExceeded(max_devices));
        }
        self.tensor_split.clear();
        self.tensor_split.extend_from_slice(split);
        self.tensor_split.resize(max_devices, 0.0);
        self.params.tensor_split = self.tensor_split.as_ptr();
        Ok(self)
    }

    /// Each device's share of the model, as last set by
    /// [`with_tensor_split`](Self::with_tensor_split). Empty when the split is llama.cpp's
    /// free-memory default.
    #[must_use]
    pub fn tensor_split(&self) -> &[f32] {
        &self.tensor_split
    }

    /// sets `devices`
    ///
    /// The devices are specified as indices that correspond to the ggml backend device indices.
    ///
    /// The maximum number of devices is 16.
    ///
    /// You don't need to specify CPU or ACCEL devices.
    ///
    /// # Errors
    /// Returns `LlamaCppError::BackendDeviceNotFound` if any device index is invalid.
    pub fn with_devices(mut self, devices: &[usize]) -> Result<Self, LlamaCppError> {
        for dev in self.devices.iter_mut() {
            *dev = std::ptr::null_mut();
        }
        // Check device count
        let max_devices = crate::max_devices().min(LLAMA_CPP_MAX_DEVICES);
        if devices.len() > max_devices {
            return Err(LlamaCppError::MaxDevicesExceeded(max_devices));
        }
        for (i, &dev) in devices.iter().enumerate() {
            if dev >= unsafe { llama_cpp_sys_2::ggml_backend_dev_count() } {
                return Err(LlamaCppError::BackendDeviceNotFound(dev));
            }
            let backend_dev = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(dev) };
            self.devices[i] = backend_dev;
        }
        if self.devices.is_empty() {
            self.params.devices = std::ptr::null_mut();
        } else {
            self.params.devices = self.devices.as_mut_ptr();
        }
        Ok(self)
    }

    /// Set `no_alloc`
    ///
    /// If this parameter is true, don't allocate memory for the tensor data
    ///
    /// You can't use `no_alloc` with `use_mmap`, so this also sets `use_mmap` to false.
    #[must_use]
    pub fn with_no_alloc(mut self, no_alloc: bool) -> Self {
        self.params.no_alloc = no_alloc;
        if no_alloc {
            self = self.with_use_mmap(false);
        }
        self
    }

    /// Get `no_alloc`
    ///
    /// If this parameter is true, don't allocate memory for the tensor data
    #[must_use]
    pub fn no_alloc(&self) -> bool {
        self.params.no_alloc
    }

    /// Sets whether to load bundled multi-token prediction (MTP) tensors.
    #[must_use]
    pub fn with_load_mtp(mut self, load_mtp: bool) -> Self {
        self.params.load_mtp = load_mtp;
        self
    }

    /// Returns whether bundled multi-token prediction (MTP) tensors are loaded.
    #[must_use]
    pub fn load_mtp(&self) -> bool {
        self.params.load_mtp
    }

    /// Sets a callback invoked during loading with progress in `0.0..=1.0`.
    /// Returning `false` aborts the load (it then fails with `NullResult`).
    #[must_use]
    pub fn with_progress_callback<F: FnMut(f32) -> bool + 'static>(mut self, callback: F) -> Self {
        unsafe extern "C" fn trampoline<F: FnMut(f32) -> bool>(
            progress: f32,
            user_data: *mut c_void,
        ) -> bool {
            let callback = unsafe { &mut *user_data.cast::<F>() };
            callback(progress)
        }

        let mut callback = Box::new(callback);
        self.params.progress_callback_user_data =
            std::ptr::from_mut(&mut *callback).cast::<c_void>();
        self.params.progress_callback = Some(trampoline::<F>);
        self.progress_callback = Some(callback);
        self
    }
}

/// Default parameters for `LlamaModel`. (as defined in llama.cpp by `llama_model_default_params`)
/// ```
/// # use llama_cpp_2::model::params::LlamaModelParams;
/// use llama_cpp_2::model::params::LlamaSplitMode;
/// let params = LlamaModelParams::default();
/// assert_eq!(params.n_gpu_layers(), -1, "n_gpu_layers should be -1");
/// assert_eq!(params.main_gpu(), 0, "main_gpu should be 0");
/// assert_eq!(params.vocab_only(), false, "vocab_only should be false");
/// assert_eq!(params.use_mmap(), true, "use_mmap should be true");
/// assert_eq!(params.use_mlock(), false, "use_mlock should be false");
/// assert_eq!(params.split_mode(), Ok(LlamaSplitMode::Layer), "split_mode should be LAYER");
/// assert_eq!(params.devices().len(), 0, "devices should be empty");
/// assert_eq!(params.no_alloc(), false, "no_alloc should be false");
/// assert_eq!(params.load_mtp(), false, "load_mtp should be false");
/// ```
impl Default for LlamaModelParams {
    fn default() -> Self {
        let default_params = unsafe { llama_cpp_sys_2::llama_model_default_params() };
        LlamaModelParams {
            params: default_params,
            // push the next one to ensure we maintain the iterator invariant of ending with a 0
            kv_overrides: vec![llama_cpp_sys_2::llama_model_kv_override {
                key: [0; 128],
                tag: 0,
                __bindgen_anon_1: llama_cpp_sys_2::llama_model_kv_override__bindgen_ty_1 {
                    val_i64: 0,
                },
            }],
            buft_overrides: vec![llama_cpp_sys_2::llama_model_tensor_buft_override {
                pattern: std::ptr::null(),
                buft: std::ptr::null_mut(),
            }],
            buft_patterns: Vec::new(),
            devices: Box::pin([std::ptr::null_mut(); 16]),
            tensor_split: Vec::new(),
            progress_callback: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::kv_overrides::ParamOverrideValue;
    use super::{LlamaLazyMode, LlamaLoadMode, LlamaModelParams, LlamaSplitMode};
    use crate::buffer_type::BufferType;
    use std::pin::pin;

    #[test]
    fn use_extra_bufts_default_equals_upstream() {
        let raw = unsafe { llama_cpp_sys_2::llama_model_default_params() };
        let params = LlamaModelParams::default();
        assert_eq!(params.use_extra_bufts(), raw.use_extra_bufts);
        assert!(params.use_extra_bufts());
    }

    #[test]
    fn use_extra_bufts_setter_is_reflected_in_getter() {
        let params = LlamaModelParams::default().with_use_extra_bufts(false);
        assert!(!params.use_extra_bufts());
        assert!(!params.params.use_extra_bufts);
        assert!(params.with_use_extra_bufts(true).use_extra_bufts());
    }

    #[test]
    fn check_tensors_default_equals_upstream() {
        let raw = unsafe { llama_cpp_sys_2::llama_model_default_params() };
        let params = LlamaModelParams::default();
        assert_eq!(params.check_tensors(), raw.check_tensors);
        assert!(!params.check_tensors());
    }

    #[test]
    fn check_tensors_setter_is_reflected_in_getter() {
        let params = LlamaModelParams::default().with_check_tensors(true);
        assert!(params.check_tensors());
        assert!(params.params.check_tensors);
        assert!(!params.with_check_tensors(false).check_tensors());
    }

    #[test]
    fn debug_output_has_extra_bufts_and_check_tensors() {
        let text = format!("{:?}", LlamaModelParams::default());
        assert!(text.contains("use_extra_bufts: true"), "{text}");
        assert!(text.contains("check_tensors: false"), "{text}");
    }

    /// Live: a valid model loads with tensor validation on.
    #[test]
    #[ignore = "live: needs LLAMA_TEST_MODEL"]
    fn check_tensors_valid_model_loads_with_validation() {
        let backend = crate::test_env::backend();
        let path = crate::test_env::model_path();
        let params = LlamaModelParams::default().with_check_tensors(true);
        let model = crate::model::LlamaModel::load_from_file(backend, &path, &params);
        assert!(model.is_ok(), "{:?}", model.err());
    }

    #[test]
    fn no_host_defaults_to_the_llama_cpp_default_and_round_trips() {
        let raw = unsafe { llama_cpp_sys_2::llama_model_default_params() };
        let params = LlamaModelParams::default();
        assert_eq!(params.no_host(), raw.no_host);
        assert!(!params.no_host());
        let params = params.with_no_host(true);
        assert!(params.no_host());
        assert!(!params.with_no_host(false).no_host());
    }

    #[test]
    fn tensor_buft_override_patterns_empty_by_default() {
        // Fresh params carry only the null-terminator entry, so no patterns are reported.
        assert!(LlamaModelParams::default()
            .tensor_buft_override_patterns()
            .is_empty());
    }

    #[test]
    fn tensor_buft_override_patterns_reads_back_added_override() {
        // The getter is the read-only counterpart to the setter: the override added is reported and
        // the trailing null terminator is skipped. This mirrors how `fit_params` populates the same
        // buffer for the auto-fit's MoE expert offload (`add_cpu_moe_override` uses the same expert
        // tensor pattern shape the fit emits).
        let mut params = pin!(LlamaModelParams::default());
        params.as_mut().add_cpu_moe_override();
        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec!["\\.ffn_(up|down|gate|gate_up)_(ch|)exps".to_owned()],
        );
    }

    #[test]
    fn tensor_buft_override_appends_on_second_call() {
        // add_cpu_buft_override is documented as appending. After the first call the
        // vector is [filled, null-terminator]; writing the second override into the
        // terminator (then pushing a new one) is what keeps the list null-terminated.
        let mut params = pin!(LlamaModelParams::default());
        params
            .as_mut()
            .add_cpu_buft_override(c"blk\\.0\\.ffn_(up|down|gate)_(ch|)exps");
        params
            .as_mut()
            .add_cpu_buft_override(c"blk\\.1\\.ffn_(up|down|gate)_(ch|)exps");

        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec![
                "blk\\.0\\.ffn_(up|down|gate)_(ch|)exps".to_owned(),
                "blk\\.1\\.ffn_(up|down|gate)_(ch|)exps".to_owned(),
            ],
        );
    }

    #[test]
    fn kv_override_appends_on_second_call() {
        // Same [filled, null-terminator] layout as the buffer overrides: the second call has to
        // write into the terminator, not back into slot 0.
        let mut params = pin!(LlamaModelParams::default());
        params
            .as_mut()
            .append_kv_override(c"first", ParamOverrideValue::Int(1));
        params
            .as_mut()
            .append_kv_override(c"second", ParamOverrideValue::Int(2));

        let kv_overrides = params.kv_overrides().into_iter().collect::<Vec<_>>();
        assert_eq!(kv_overrides.len(), 2);
        assert_eq!(kv_overrides[0].0.to_bytes(), b"first");
        assert_eq!(kv_overrides[1].0.to_bytes(), b"second");
        assert_eq!(kv_overrides[1].1, ParamOverrideValue::Int(2));
    }

    #[test]
    fn tensor_split_round_trips_and_pads() {
        let max = crate::max_devices();
        let params = LlamaModelParams::default()
            .with_tensor_split(&[0.25, 0.75])
            .expect("two devices is under any max");
        assert_eq!(params.tensor_split().len(), max);
        assert_eq!(&params.tensor_split()[..2], &[0.25, 0.75]);
        assert!(params.tensor_split()[2..].iter().all(|share| *share == 0.0));

        // The pointer must survive the moves builder chaining performs.
        let params = params.with_n_gpu_layers(99);
        assert_eq!(&params.tensor_split()[..2], &[0.25, 0.75]);

        let cleared = params.with_tensor_split(&[]).expect("empty clears");
        assert!(cleared.tensor_split().is_empty());
    }

    #[test]
    fn tensor_split_rejects_more_devices_than_llama_supports() {
        let too_many = vec![1.0_f32; crate::max_devices() + 1];
        assert!(LlamaModelParams::default()
            .with_tensor_split(&too_many)
            .is_err());
    }

    #[test]
    fn tensor_split_mode_round_trips() {
        assert_eq!(
            LlamaSplitMode::try_from(llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR),
            Ok(LlamaSplitMode::Tensor)
        );
        assert_eq!(
            u32::from(LlamaSplitMode::Tensor),
            llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR as u32
        );
        assert_eq!(
            i32::from(LlamaSplitMode::Tensor),
            llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR as i32
        );
    }

    #[test]
    fn load_mtp_round_trips() {
        let params = LlamaModelParams::default();
        assert!(!params.load_mtp());

        let params = params.with_load_mtp(true);
        assert!(params.load_mtp());

        let params = params.with_load_mtp(false);
        assert!(!params.load_mtp());
    }

    #[test]
    fn progress_callback_round_trips_and_can_abort() {
        use super::LlamaModelParams;
        use std::cell::Cell;
        use std::rc::Rc;

        let calls = Rc::new(Cell::new(0_u32));
        let counter = Rc::clone(&calls);
        let params = LlamaModelParams::default().with_progress_callback(move |_progress| {
            counter.set(counter.get() + 1);
            false
        });

        assert!(params.params.progress_callback.is_some());
        assert!(!params.params.progress_callback_user_data.is_null());

        let trampoline = params.params.progress_callback.unwrap();
        let user_data = params.params.progress_callback_user_data;
        let first = unsafe { trampoline(0.5, user_data) };
        let second = unsafe { trampoline(1.0, user_data) };

        assert!(!first && !second, "returning false signals an abort");
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn load_mode_round_trips_every_variant() {
        for mode in [
            LlamaLoadMode::Auto,
            LlamaLoadMode::None,
            LlamaLoadMode::Mmap,
            LlamaLoadMode::Mlock,
            LlamaLoadMode::MmapMlock,
            LlamaLoadMode::DirectIo,
        ] {
            assert_eq!(
                LlamaModelParams::default().with_load_mode(mode).load_mode(),
                mode
            );
        }
        assert_eq!(LlamaModelParams::default().load_mode(), LlamaLoadMode::Auto);
    }

    #[test]
    fn load_mode_stays_consistent_with_use_mmap_and_use_mlock() {
        let params = LlamaModelParams::default()
            .with_load_mode(LlamaLoadMode::MmapMlock)
            .with_use_mmap(false);
        assert_eq!(params.load_mode(), LlamaLoadMode::Mlock);

        let params = LlamaModelParams::default()
            .with_use_mmap(true)
            .with_use_mlock(true);
        assert_eq!(params.load_mode(), LlamaLoadMode::MmapMlock);
        let params = LlamaModelParams::default()
            .with_use_mmap(false)
            .with_use_mlock(false);
        assert_eq!(params.load_mode(), LlamaLoadMode::None);
    }

    #[test]
    fn lazy_mode_round_trips_every_variant() {
        for mode in [LlamaLazyMode::Off, LlamaLazyMode::Auto, LlamaLazyMode::On] {
            assert_eq!(
                LlamaModelParams::default().with_lazy_mode(mode).lazy_mode(),
                mode
            );
        }
        assert_eq!(LlamaModelParams::default().lazy_mode(), LlamaLazyMode::Auto);
    }

    #[test]
    fn buft_override_keeps_patterns_in_insertion_order_after_the_source_is_dropped() {
        let _ = crate::test_env::backend();
        let mut params = LlamaModelParams::default();
        {
            let first = String::from("ffn_.*_exps");
            let second = String::from("blk\\.0\\..*");
            params.add_buft_override(&first, BufferType::cpu()).unwrap();
            params
                .add_buft_override(&second, BufferType::cpu())
                .unwrap();
        }
        // The params move, as builder chaining moves them; the patterns must stay valid.
        let params = params.with_n_gpu_layers(1);
        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec!["ffn_.*_exps".to_owned(), "blk\\.0\\..*".to_owned()],
        );
        assert!(!params.params.tensor_buft_overrides.is_null());
    }

    #[cfg(feature = "common")]
    #[test]
    fn buft_override_rejects_an_invalid_regex_with_the_regex_message() {
        use super::BuftOverrideError;
        let _ = crate::test_env::backend();
        let mut params = LlamaModelParams::default();
        let err = params
            .add_buft_override("blk.(0", BufferType::cpu())
            .expect_err("unbalanced parenthesis is not a regex");
        match err {
            BuftOverrideError::InvalidPattern(message) => assert!(!message.is_empty()),
            other => panic!("unexpected error {other:?}"),
        }
        assert!(params.tensor_buft_override_patterns().is_empty());
    }

    #[cfg(feature = "common")]
    #[test]
    fn fit_params_keeps_preset_overrides_when_the_call_fails_on_a_missing_path() {
        use super::FitError;
        use crate::context::params::LlamaContextParams;
        let _ = crate::test_env::backend();
        let mut params = LlamaModelParams::default();
        params
            .add_buft_override("token_embd", BufferType::cpu())
            .unwrap();
        let mut params = std::pin::pin!(params);
        let mut cparams = LlamaContextParams::default();
        let mut margins = vec![0usize; crate::max_devices()];
        let err = params
            .as_mut()
            .fit_params(
                &[c"/definitely/not/here.gguf"],
                None,
                &mut cparams,
                &mut margins,
                512,
                llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
            )
            .expect_err("a missing model cannot be fitted");
        assert!(matches!(err, FitError::Error | FitError::Failure));
        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec!["token_embd".to_owned()]
        );
        assert!(!params.params.tensor_buft_overrides.is_null());
    }

    #[cfg(feature = "common")]
    #[test]
    fn fit_params_rejects_an_empty_path_list() {
        use super::FitError;
        use crate::context::params::LlamaContextParams;
        let mut params = std::pin::pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let mut margins = vec![0usize; crate::max_devices()];
        let err = params
            .as_mut()
            .fit_params(
                &[],
                None,
                &mut cparams,
                &mut margins,
                512,
                llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
            )
            .expect_err("no paths cannot be fitted");
        assert_eq!(err, FitError::Error);
    }

    /// Live: fit a model with an MTP head together with its MTP draft context.
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "live: needs LLAMA_TEST_MTP_MODEL"]
    fn fit_params_live_mtp_extra_model() {
        use super::FitExtraModel;
        use crate::context::params::{LlamaContextParams, LlamaContextType};
        use std::ffi::CString;
        let _ = crate::test_env::backend();
        let path = crate::test_env::mtp_model_path();
        let cpath = CString::new(path.to_str().expect("utf8 path")).unwrap();
        let mut params = std::pin::pin!(LlamaModelParams::default().with_load_mtp(true));
        let mut cparams = LlamaContextParams::default();
        let draft_model = LlamaModelParams::default().with_load_mtp(true);
        let draft_ctx = LlamaContextParams::default()
            .with_context_type(LlamaContextType::Mtp)
            .with_n_rs_seq(0);
        let mut margins = vec![0usize; crate::max_devices()];
        let result = params.as_mut().fit_params(
            &[cpath.as_c_str()],
            Some(
                FitExtraModel::new(&[cpath.as_c_str()], &draft_model, &draft_ctx)
                    .with_shares_model(true),
            ),
            &mut cparams,
            &mut margins,
            512,
            llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
        );
        assert!(result.is_ok(), "fit with an MTP extra model: {result:?}");
    }

    #[cfg(feature = "common")]
    #[test]
    fn fit_extra_model_defaults_to_not_shared() {
        use super::FitExtraModel;
        use crate::context::params::LlamaContextParams;
        let model = LlamaModelParams::default();
        let ctx = LlamaContextParams::default();
        let extra = FitExtraModel::new(&[], &model, &ctx);
        assert!(!extra.shares_model);
        assert!(!extra.shares_compute);
        let extra = extra.with_shares_model(true).with_shares_compute(true);
        assert!(extra.shares_model);
        assert!(extra.shares_compute);
    }

    /// Live: with shared compute buffers the fit counts less memory, so it never picks a smaller
    /// context.
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "live: needs LLAMA_TEST_MTP_MODEL"]
    fn fit_extra_model_shared_compute_buffers() {
        use super::FitExtraModel;
        use crate::context::params::{LlamaContextParams, LlamaContextType};
        use std::ffi::CString;
        let _ = crate::test_env::backend();
        let path = crate::test_env::mtp_model_path();
        let cpath = CString::new(path.to_str().expect("utf8 path")).unwrap();
        let draft_model = LlamaModelParams::default().with_load_mtp(true);
        let draft_ctx = LlamaContextParams::default()
            .with_context_type(LlamaContextType::Mtp)
            .with_n_rs_seq(0);
        let fit = |shares_compute: bool| {
            let mut params = std::pin::pin!(LlamaModelParams::default().with_load_mtp(true));
            let mut cparams = LlamaContextParams::default();
            let mut margins = vec![0usize; crate::max_devices()];
            params
                .as_mut()
                .fit_params(
                    &[cpath.as_c_str()],
                    Some(
                        FitExtraModel::new(&[cpath.as_c_str()], &draft_model, &draft_ctx)
                            .with_shares_model(true)
                            .with_shares_compute(shares_compute),
                    ),
                    &mut cparams,
                    &mut margins,
                    512,
                    llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
                )
                .expect("fit succeeds")
                .n_ctx
        };
        let separate = fit(false);
        let shared = fit(true);
        assert!(
            shared >= separate,
            "shared compute gave n_ctx {shared}, separate gave {separate}"
        );
    }
}
