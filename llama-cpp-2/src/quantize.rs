//! Quantize a GGUF model file to another GGUF file.
//!
//! [`QuantizeParams`] is a builder that covers every field of llama.cpp's
//! `llama_model_quantize_params`. It owns all the data that the C parameters point to, so the
//! builder can outlive the values it was made from. The raw C struct is only built for the
//! duration of a [`model_quantize`] call.
//!
//! ```no_run
//! use llama_cpp_2::quantize::{model_quantize, LlamaFtype, QuantizeParams};
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let params = QuantizeParams::default()
//!     .with_ftype(LlamaFtype::MostlyQ4KM)
//!     .with_nthread(8);
//! model_quantize(Path::new("model-f16.gguf"), Path::new("model-q4_k_m.gguf"), &params)?;
//! # Ok(())
//! # }
//! ```
//!
//! A progress-style abort callback can stop a long run:
//!
//! ```no_run
//! use llama_cpp_2::quantize::{model_quantize, QuantizeParams};
//! use std::path::Path;
//! use std::sync::atomic::{AtomicBool, Ordering};
//! use std::sync::Arc;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let stop = Arc::new(AtomicBool::new(false));
//! let flag = Arc::clone(&stop);
//! let params = QuantizeParams::default().with_abort_callback(move || flag.load(Ordering::Relaxed));
//! // `stop.store(true, Ordering::Relaxed)` from another thread aborts the run.
//! model_quantize(Path::new("in.gguf"), Path::new("out.gguf"), &params)?;
//! # Ok(())
//! # }
//! ```

use std::ffi::{c_char, c_void, CStr, CString, NulError};
use std::fmt::{self, Debug};
use std::marker::PhantomData;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::model::params::kv_overrides::ParamOverrideValue;

/// The size of the key field of a llama.cpp key-value override.
const KV_KEY_CAPACITY: usize = 128;

/// Errors from building quantization parameters or running a quantization.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum QuantizeError {
    /// A string contained a NUL byte and cannot be passed to C.
    #[error("string contains a NUL byte: {0}")]
    NulError(#[from] NulError),
    /// A key-value override key does not fit the 128-byte C field (the NUL terminator included).
    #[error("key of {len} bytes is too long, keys must be shorter than {KV_KEY_CAPACITY} bytes")]
    KeyTooLong {
        /// Length of the offending key in bytes.
        len: usize,
    },
    /// A value cannot be passed to llama.cpp, for example a path that is not valid UTF-8.
    #[error("invalid value: {0}")]
    InvalidValue(&'static str),
    /// llama.cpp reported that the quantization failed (or was aborted).
    #[error("llama.cpp failed to quantize the model")]
    Failed,
}

// ---------------------------------------------------------------------------------------------
// Enums mirroring the vendored constants
// ---------------------------------------------------------------------------------------------

macro_rules! raw_enum {
    (
        $(#[$meta:meta])*
        $name:ident ($raw:ty) {
            $( $(#[$vmeta:meta])* $variant:ident = $konst:ident ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            $( $(#[$vmeta])* $variant, )+
            /// A value that this crate does not know, kept as it was received.
            Unknown(u32),
        }

        impl From<$raw> for $name {
            #[allow(clippy::unnecessary_cast, clippy::cast_possible_truncation)]
            fn from(raw: $raw) -> Self {
                match raw {
                    $( llama_cpp_sys_2::$konst => Self::$variant, )+
                    other => Self::Unknown(other as u32),
                }
            }
        }

        impl From<$name> for $raw {
            #[allow(clippy::unnecessary_cast, clippy::cast_possible_truncation)]
            fn from(value: $name) -> Self {
                match value {
                    $( $name::$variant => llama_cpp_sys_2::$konst, )+
                    $name::Unknown(other) => other as $raw,
                }
            }
        }
    };
}

raw_enum! {
    /// A llama.cpp model file type (`llama_ftype`): the quantization scheme of a model file.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
    #[non_exhaustive]
    LlamaFtype (llama_cpp_sys_2::llama_ftype) {
        /// All tensors in F32.
        AllF32 = LLAMA_FTYPE_ALL_F32,
        /// Mostly F16.
        MostlyF16 = LLAMA_FTYPE_MOSTLY_F16,
        /// Mostly Q4_0.
        MostlyQ4_0 = LLAMA_FTYPE_MOSTLY_Q4_0,
        /// Mostly Q4_1.
        MostlyQ4_1 = LLAMA_FTYPE_MOSTLY_Q4_1,
        /// Mostly Q8_0.
        MostlyQ8_0 = LLAMA_FTYPE_MOSTLY_Q8_0,
        /// Mostly Q5_0.
        MostlyQ5_0 = LLAMA_FTYPE_MOSTLY_Q5_0,
        /// Mostly Q5_1.
        MostlyQ5_1 = LLAMA_FTYPE_MOSTLY_Q5_1,
        /// Mostly Q2_K.
        MostlyQ2K = LLAMA_FTYPE_MOSTLY_Q2_K,
        /// Mostly Q3_K_S.
        MostlyQ3KS = LLAMA_FTYPE_MOSTLY_Q3_K_S,
        /// Mostly Q3_K_M.
        MostlyQ3KM = LLAMA_FTYPE_MOSTLY_Q3_K_M,
        /// Mostly Q3_K_L.
        MostlyQ3KL = LLAMA_FTYPE_MOSTLY_Q3_K_L,
        /// Mostly Q4_K_S.
        MostlyQ4KS = LLAMA_FTYPE_MOSTLY_Q4_K_S,
        /// Mostly Q4_K_M.
        MostlyQ4KM = LLAMA_FTYPE_MOSTLY_Q4_K_M,
        /// Mostly Q5_K_S.
        MostlyQ5KS = LLAMA_FTYPE_MOSTLY_Q5_K_S,
        /// Mostly Q5_K_M.
        MostlyQ5KM = LLAMA_FTYPE_MOSTLY_Q5_K_M,
        /// Mostly Q6_K.
        MostlyQ6K = LLAMA_FTYPE_MOSTLY_Q6_K,
        /// Mostly IQ2_XXS.
        MostlyIq2Xxs = LLAMA_FTYPE_MOSTLY_IQ2_XXS,
        /// Mostly IQ2_XS.
        MostlyIq2Xs = LLAMA_FTYPE_MOSTLY_IQ2_XS,
        /// Mostly Q2_K_S.
        MostlyQ2KS = LLAMA_FTYPE_MOSTLY_Q2_K_S,
        /// Mostly IQ3_XS.
        MostlyIq3Xs = LLAMA_FTYPE_MOSTLY_IQ3_XS,
        /// Mostly IQ3_XXS.
        MostlyIq3Xxs = LLAMA_FTYPE_MOSTLY_IQ3_XXS,
        /// Mostly IQ1_S.
        MostlyIq1S = LLAMA_FTYPE_MOSTLY_IQ1_S,
        /// Mostly IQ4_NL.
        MostlyIq4Nl = LLAMA_FTYPE_MOSTLY_IQ4_NL,
        /// Mostly IQ3_S.
        MostlyIq3S = LLAMA_FTYPE_MOSTLY_IQ3_S,
        /// Mostly IQ3_M.
        MostlyIq3M = LLAMA_FTYPE_MOSTLY_IQ3_M,
        /// Mostly IQ2_S.
        MostlyIq2S = LLAMA_FTYPE_MOSTLY_IQ2_S,
        /// Mostly IQ2_M.
        MostlyIq2M = LLAMA_FTYPE_MOSTLY_IQ2_M,
        /// Mostly IQ4_XS.
        MostlyIq4Xs = LLAMA_FTYPE_MOSTLY_IQ4_XS,
        /// Mostly IQ1_M.
        MostlyIq1M = LLAMA_FTYPE_MOSTLY_IQ1_M,
        /// Mostly BF16.
        MostlyBf16 = LLAMA_FTYPE_MOSTLY_BF16,
        /// Mostly TQ1_0.
        MostlyTq1_0 = LLAMA_FTYPE_MOSTLY_TQ1_0,
        /// Mostly TQ2_0.
        MostlyTq2_0 = LLAMA_FTYPE_MOSTLY_TQ2_0,
        /// Mostly MXFP4 (mixture-of-experts layers).
        MostlyMxfp4Moe = LLAMA_FTYPE_MOSTLY_MXFP4_MOE,
        /// Mostly NVFP4.
        MostlyNvfp4 = LLAMA_FTYPE_MOSTLY_NVFP4,
        /// Mostly Q1_0.
        MostlyQ1_0 = LLAMA_FTYPE_MOSTLY_Q1_0,
        /// Mostly Q2_0.
        MostlyQ2_0 = LLAMA_FTYPE_MOSTLY_Q2_0,
        /// Mostly F8_E4M3.
        MostlyF8E4m3 = LLAMA_FTYPE_MOSTLY_F8_E4M3,
        /// Mostly PTQ1_0 (ternary, group size 128; 1-D tensors are not quantized).
        MostlyPtq1_0 = LLAMA_FTYPE_MOSTLY_PTQ1_0,
        /// The file type was not specified in the file and has been guessed.
        Guessed = LLAMA_FTYPE_GUESSED,
    }
}

impl LlamaFtype {
    /// The human-readable name that llama.cpp uses for this file type (`llama_ftype_name`).
    #[must_use]
    pub fn name(self) -> &'static str {
        let raw = llama_cpp_sys_2::llama_ftype::from(self);
        let ptr = unsafe { llama_cpp_sys_2::llama_ftype_name(raw) };
        if ptr.is_null() {
            return "";
        }
        // SAFETY: llama.cpp returns a pointer to a string with static storage duration.
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
    }
}

raw_enum! {
    /// A ggml tensor type (`ggml_type`).
    ///
    /// This is separate from [`KvCacheType`](crate::context::params::KvCacheType), which only
    /// lists the types that a KV cache supports.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
    #[non_exhaustive]
    GgmlType (llama_cpp_sys_2::ggml_type) {
        /// 32-bit float.
        F32 = GGML_TYPE_F32,
        /// 16-bit float.
        F16 = GGML_TYPE_F16,
        /// Q4_0.
        Q4_0 = GGML_TYPE_Q4_0,
        /// Q4_1.
        Q4_1 = GGML_TYPE_Q4_1,
        /// Q5_0.
        Q5_0 = GGML_TYPE_Q5_0,
        /// Q5_1.
        Q5_1 = GGML_TYPE_Q5_1,
        /// Q8_0.
        Q8_0 = GGML_TYPE_Q8_0,
        /// Q8_1.
        Q8_1 = GGML_TYPE_Q8_1,
        /// Q2_K.
        Q2K = GGML_TYPE_Q2_K,
        /// Q3_K.
        Q3K = GGML_TYPE_Q3_K,
        /// Q4_K.
        Q4K = GGML_TYPE_Q4_K,
        /// Q5_K.
        Q5K = GGML_TYPE_Q5_K,
        /// Q6_K.
        Q6K = GGML_TYPE_Q6_K,
        /// Q8_K.
        Q8K = GGML_TYPE_Q8_K,
        /// IQ2_XXS.
        Iq2Xxs = GGML_TYPE_IQ2_XXS,
        /// IQ2_XS.
        Iq2Xs = GGML_TYPE_IQ2_XS,
        /// IQ3_XXS.
        Iq3Xxs = GGML_TYPE_IQ3_XXS,
        /// IQ1_S.
        Iq1S = GGML_TYPE_IQ1_S,
        /// IQ4_NL.
        Iq4Nl = GGML_TYPE_IQ4_NL,
        /// IQ3_S.
        Iq3S = GGML_TYPE_IQ3_S,
        /// IQ2_S.
        Iq2S = GGML_TYPE_IQ2_S,
        /// IQ4_XS.
        Iq4Xs = GGML_TYPE_IQ4_XS,
        /// 8-bit integer.
        I8 = GGML_TYPE_I8,
        /// 16-bit integer.
        I16 = GGML_TYPE_I16,
        /// 32-bit integer.
        I32 = GGML_TYPE_I32,
        /// 64-bit integer.
        I64 = GGML_TYPE_I64,
        /// 64-bit float.
        F64 = GGML_TYPE_F64,
        /// IQ1_M.
        Iq1M = GGML_TYPE_IQ1_M,
        /// bfloat16.
        Bf16 = GGML_TYPE_BF16,
        /// TQ1_0.
        Tq1_0 = GGML_TYPE_TQ1_0,
        /// TQ2_0.
        Tq2_0 = GGML_TYPE_TQ2_0,
        /// MXFP4.
        Mxfp4 = GGML_TYPE_MXFP4,
        /// NVFP4.
        Nvfp4 = GGML_TYPE_NVFP4,
        /// Q1_0.
        Q1_0 = GGML_TYPE_Q1_0,
        /// Q2_0.
        Q2_0 = GGML_TYPE_Q2_0,
        /// 8-bit float (E4M3).
        F8E4m3 = GGML_TYPE_F8_E4M3,
        /// PTQ1_0 (ternary, group size 128).
        Ptq1_0 = GGML_TYPE_PTQ1_0,
    }
}

// ---------------------------------------------------------------------------------------------
// Owned inputs
// ---------------------------------------------------------------------------------------------

/// Named tensor data, used for importance matrices, activations and statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizeTensorData {
    name: CString,
    data: Vec<f32>,
}

impl QuantizeTensorData {
    /// Creates a named data entry. The name is the tensor name the data belongs to.
    ///
    /// # Errors
    ///
    /// Returns [`QuantizeError::NulError`] if `name` contains a NUL byte.
    pub fn new(name: &str, data: Vec<f32>) -> Result<Self, QuantizeError> {
        Ok(Self {
            name: CString::new(name)?,
            data,
        })
    }

    /// The tensor name.
    #[must_use]
    pub fn name(&self) -> &CStr {
        &self.name
    }

    /// The data values.
    #[must_use]
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}

/// A measured delta-KL row: how much quantizing tensor `name` to type `ty` changes the output
/// distribution, as a KL divergence.
///
/// The rows are used only with a target bpw or a target size
/// ([`QuantizeParams::with_target_bpw`], [`QuantizeParams::with_target_size`]): the search scores
/// the types of a tensor with them. They come from an importance-matrix run that measured them
/// (`llama-imatrix --dkl-probe`). This crate takes the rows as values; it does not read them from
/// an imatrix file.
///
/// llama.cpp rejects two rows with the same name and type, and a type that is out of range;
/// [`model_quantize`] then returns [`QuantizeError::Failed`].
#[derive(Debug, Clone, PartialEq)]
pub struct DklProbe {
    name: CString,
    ty: GgmlType,
    dkl: f64,
}

impl DklProbe {
    /// Creates a probe row.
    ///
    /// # Errors
    ///
    /// Returns [`QuantizeError::NulError`] if `name` contains a NUL byte.
    pub fn new(name: &str, ty: GgmlType, dkl: f64) -> Result<Self, QuantizeError> {
        Ok(Self {
            name: CString::new(name)?,
            ty,
            dkl,
        })
    }

    /// The tensor name.
    #[must_use]
    pub fn name(&self) -> &CStr {
        &self.name
    }

    /// The tensor type the row was measured for.
    #[must_use]
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// The measured delta-KL value.
    #[must_use]
    pub fn dkl(&self) -> f64 {
        self.dkl
    }
}

/// How the target-bits-per-weight search is checkpointed.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum QuantizeStateFile {
    /// Checkpoint to llama.cpp's default file name.
    DefaultName,
    /// Checkpoint to this path.
    Path(PathBuf),
}

type AbortFn = dyn FnMut() -> bool + Send;

/// The abort callback, shared between clones of [`QuantizeParams`].
#[derive(Clone)]
struct AbortCallback(Arc<Mutex<Box<AbortFn>>>);

impl Debug for AbortCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AbortCallback(..)")
    }
}

/// Called by llama.cpp to poll for an abort request.
///
/// A panic in the user closure, or a lock poisoned by an earlier panic, counts as an abort
/// request: unwinding must not cross the FFI boundary.
///
/// # Safety
///
/// `data` must point to a live `Mutex<Box<dyn FnMut() -> bool + Send>>`.
unsafe extern "C" fn abort_trampoline(data: *mut c_void) -> bool {
    // SAFETY: guaranteed by the caller, see `RawQuantizeParams::new`.
    let callback = unsafe { &*data.cast::<Mutex<Box<AbortFn>>>() };
    let Ok(mut guard) = callback.lock() else {
        return true;
    };
    catch_unwind(AssertUnwindSafe(|| (*guard)())).unwrap_or(true)
}

// ---------------------------------------------------------------------------------------------
// QuantizeParams
// ---------------------------------------------------------------------------------------------

/// Parameters for [`model_quantize`].
///
/// `QuantizeParams::default()` equals llama.cpp's `llama_model_quantize_default_params()`.
/// The builder owns everything it refers to; see the module documentation.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct QuantizeParams {
    nthread: i32,
    ftype: LlamaFtype,
    output_tensor_type: Option<GgmlType>,
    token_embedding_type: Option<GgmlType>,
    allow_requantize: bool,
    quantize_output_tensor: bool,
    only_copy: bool,
    pure: bool,
    keep_split: bool,
    dry_run: bool,
    max_buf_size: usize,
    target_bpw: Option<f32>,
    target_size: Option<i64>,
    imatrix: Vec<QuantizeTensorData>,
    activations: Vec<QuantizeTensorData>,
    statistics: Vec<QuantizeTensorData>,
    dkl_probes: Vec<DklProbe>,
    stats_schema: Vec<CString>,
    kv_overrides: Vec<(CString, ParamOverrideValue)>,
    tensor_type_overrides: Vec<(CString, GgmlType)>,
    target_exclude: Vec<GgmlType>,
    prune_layers: Vec<i32>,
    state_file: Option<QuantizeStateFile>,
    /// The C string for `state_file`, validated when it is set.
    state_file_c: Option<CString>,
    abort_callback: Option<AbortCallback>,
}

impl Default for QuantizeParams {
    fn default() -> Self {
        let raw = unsafe { llama_cpp_sys_2::llama_model_quantize_default_params() };
        let optional_type = |raw: llama_cpp_sys_2::ggml_type| {
            (raw != llama_cpp_sys_2::GGML_TYPE_COUNT).then(|| GgmlType::from(raw))
        };
        Self {
            nthread: raw.nthread,
            ftype: LlamaFtype::from(raw.ftype),
            output_tensor_type: optional_type(raw.output_tensor_type),
            token_embedding_type: optional_type(raw.token_embedding_type),
            allow_requantize: raw.allow_requantize,
            quantize_output_tensor: raw.quantize_output_tensor,
            only_copy: raw.only_copy,
            pure: raw.pure_,
            keep_split: raw.keep_split,
            dry_run: raw.dry_run,
            max_buf_size: raw.max_buf_size,
            target_bpw: (raw.target_bpw >= 0.0).then_some(raw.target_bpw),
            target_size: (raw.target_size >= 0).then_some(raw.target_size),
            imatrix: Vec::new(),
            activations: Vec::new(),
            statistics: Vec::new(),
            dkl_probes: Vec::new(),
            stats_schema: Vec::new(),
            kv_overrides: Vec::new(),
            tensor_type_overrides: Vec::new(),
            target_exclude: Vec::new(),
            prune_layers: Vec::new(),
            state_file: None,
            state_file_c: None,
            abort_callback: None,
        }
    }
}

macro_rules! scalar_accessors {
    ($( $(#[$meta:meta])* $field:ident : $ty:ty, $setter:ident; )+) => {
        $(
            $(#[$meta])*
            #[must_use]
            pub fn $setter(mut self, $field: $ty) -> Self {
                self.$field = $field;
                self
            }

            /// Returns the current value, see the matching `with_` setter.
            #[must_use]
            pub fn $field(&self) -> $ty {
                self.$field
            }
        )+
    };
}

impl QuantizeParams {
    scalar_accessors! {
        /// Number of threads to quantize with. Zero or less uses the hardware concurrency.
        nthread: i32, with_nthread;
        /// The file type to quantize to.
        ftype: LlamaFtype, with_ftype;
        /// Type of the output tensor. `None` lets llama.cpp choose.
        output_tensor_type: Option<GgmlType>, with_output_tensor_type;
        /// Type of the token embeddings. `None` lets llama.cpp choose.
        token_embedding_type: Option<GgmlType>, with_token_embedding_type;
        /// Allow quantizing tensors that are already quantized.
        allow_requantize: bool, with_allow_requantize;
        /// Quantize the output tensor.
        quantize_output_tensor: bool, with_quantize_output_tensor;
        /// Only copy the tensors, without quantizing them.
        only_copy: bool, with_only_copy;
        /// Quantize all tensors to the default type.
        pure: bool, with_pure;
        /// Quantize to the same number of shards.
        keep_split: bool, with_keep_split;
        /// Compute and print the final size without writing a model.
        dry_run: bool, with_dry_run;
        /// Maximum bytes of tensor rows kept in memory at once. 0 means llama.cpp's default.
        max_buf_size: usize, with_max_buf_size;
    }

    /// Sets the target bits per weight. llama.cpp then chooses tensor types to reach it.
    ///
    /// Values below zero mean "disabled" to llama.cpp, so use
    /// [`without_target_bpw`](Self::without_target_bpw) to turn the target off.
    #[must_use]
    pub fn with_target_bpw(mut self, bpw: f32) -> Self {
        self.target_bpw = Some(bpw);
        self
    }

    /// Disables the bits-per-weight target (the default).
    #[must_use]
    pub fn without_target_bpw(mut self) -> Self {
        self.target_bpw = None;
        self
    }

    /// The target bits per weight, if one is set.
    #[must_use]
    pub fn target_bpw(&self) -> Option<f32> {
        self.target_bpw
    }

    /// Sets the target file size in bytes. llama.cpp then chooses tensor types to reach it.
    ///
    /// Values below zero mean "disabled" to llama.cpp, so use
    /// [`without_target_size`](Self::without_target_size) to turn the target off.
    #[must_use]
    pub fn with_target_size(mut self, bytes: i64) -> Self {
        self.target_size = Some(bytes);
        self
    }

    /// Disables the file size target (the default).
    #[must_use]
    pub fn without_target_size(mut self) -> Self {
        self.target_size = None;
        self
    }

    /// The target file size in bytes, if one is set.
    #[must_use]
    pub fn target_size(&self) -> Option<i64> {
        self.target_size
    }

    /// Sets the importance matrix data. An empty collection means "no importance matrix".
    #[must_use]
    pub fn with_imatrix(mut self, data: impl IntoIterator<Item = QuantizeTensorData>) -> Self {
        self.imatrix = data.into_iter().collect();
        self
    }

    /// The importance matrix data.
    #[must_use]
    pub fn imatrix(&self) -> &[QuantizeTensorData] {
        &self.imatrix
    }

    /// Sets the activations data. An empty collection means "no activations".
    #[must_use]
    pub fn with_activations(mut self, data: impl IntoIterator<Item = QuantizeTensorData>) -> Self {
        self.activations = data.into_iter().collect();
        self
    }

    /// The activations data.
    #[must_use]
    pub fn activations(&self) -> &[QuantizeTensorData] {
        &self.activations
    }

    /// Sets the statistics data. An empty collection means "no statistics".
    #[must_use]
    pub fn with_statistics(mut self, data: impl IntoIterator<Item = QuantizeTensorData>) -> Self {
        self.statistics = data.into_iter().collect();
        self
    }

    /// The statistics data.
    #[must_use]
    pub fn statistics(&self) -> &[QuantizeTensorData] {
        &self.statistics
    }

    /// Sets the measured delta-KL probe rows. An empty collection means "no probe rows".
    ///
    /// The rows are used only with a target bpw or a target size; see [`DklProbe`] for where they
    /// come from.
    #[must_use]
    pub fn with_dkl_probes(mut self, probes: impl IntoIterator<Item = DklProbe>) -> Self {
        self.dkl_probes = probes.into_iter().collect();
        self
    }

    /// The measured delta-KL probe rows.
    #[must_use]
    pub fn dkl_probes(&self) -> &[DklProbe] {
        &self.dkl_probes
    }

    /// Sets the statistics schema names. An empty collection means "no schema".
    ///
    /// # Errors
    ///
    /// Returns [`QuantizeError::NulError`] if a name contains a NUL byte. The builder is
    /// unchanged in that case.
    pub fn with_stats_schema<S: AsRef<str>>(
        mut self,
        names: impl IntoIterator<Item = S>,
    ) -> Result<Self, QuantizeError> {
        self.stats_schema = names
            .into_iter()
            .map(|name| CString::new(name.as_ref()).map_err(QuantizeError::from))
            .collect::<Result<_, _>>()?;
        Ok(self)
    }

    /// The statistics schema names.
    #[must_use]
    pub fn stats_schema(&self) -> &[CString] {
        &self.stats_schema
    }

    /// Sets the metadata overrides, as `(key, value)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`QuantizeError::KeyTooLong`] for a key of 128 bytes or more, and
    /// [`QuantizeError::NulError`] for a key with a NUL byte.
    pub fn with_kv_overrides<S: AsRef<str>>(
        mut self,
        overrides: impl IntoIterator<Item = (S, ParamOverrideValue)>,
    ) -> Result<Self, QuantizeError> {
        self.kv_overrides = overrides
            .into_iter()
            .map(|(key, value)| {
                let key = key.as_ref();
                if key.len() >= KV_KEY_CAPACITY {
                    return Err(QuantizeError::KeyTooLong { len: key.len() });
                }
                Ok((CString::new(key)?, value))
            })
            .collect::<Result<_, _>>()?;
        Ok(self)
    }

    /// The metadata overrides.
    #[must_use]
    pub fn kv_overrides(&self) -> &[(CString, ParamOverrideValue)] {
        &self.kv_overrides
    }

    /// Sets tensor-type overrides, as `(tensor name pattern, type)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`QuantizeError::NulError`] if a pattern contains a NUL byte.
    pub fn with_tensor_type_overrides<S: AsRef<str>>(
        mut self,
        overrides: impl IntoIterator<Item = (S, GgmlType)>,
    ) -> Result<Self, QuantizeError> {
        self.tensor_type_overrides = overrides
            .into_iter()
            .map(|(pattern, ty)| Ok((CString::new(pattern.as_ref())?, ty)))
            .collect::<Result<_, QuantizeError>>()?;
        Ok(self)
    }

    /// The tensor-type overrides.
    #[must_use]
    pub fn tensor_type_overrides(&self) -> &[(CString, GgmlType)] {
        &self.tensor_type_overrides
    }

    /// Sets the tensor types that the target-bpw / target-size search must not use.
    #[must_use]
    pub fn with_target_exclude(mut self, types: impl IntoIterator<Item = GgmlType>) -> Self {
        self.target_exclude = types.into_iter().collect();
        self
    }

    /// The excluded tensor types.
    #[must_use]
    pub fn target_exclude(&self) -> &[GgmlType] {
        &self.target_exclude
    }

    /// Sets the layer indices to prune from the model.
    #[must_use]
    pub fn with_prune_layers(mut self, layers: impl IntoIterator<Item = i32>) -> Self {
        self.prune_layers = layers.into_iter().collect();
        self
    }

    /// The layer indices to prune.
    #[must_use]
    pub fn prune_layers(&self) -> &[i32] {
        &self.prune_layers
    }

    /// Enables checkpointing of the target-bpw search to `state_file`.
    ///
    /// # Errors
    ///
    /// Returns an error if the path contains a NUL byte or is not valid UTF-8. The builder is
    /// unchanged in that case.
    pub fn with_state_file(mut self, state_file: QuantizeStateFile) -> Result<Self, QuantizeError> {
        let c_string = match &state_file {
            // An empty name enables checkpointing with llama.cpp's default file name.
            QuantizeStateFile::DefaultName => CString::default(),
            QuantizeStateFile::Path(path) => {
                let path = path.to_str().ok_or(QuantizeError::InvalidValue(
                    "state file path is not valid UTF-8",
                ))?;
                CString::new(path)?
            }
        };
        self.state_file = Some(state_file);
        self.state_file_c = Some(c_string);
        Ok(self)
    }

    /// Disables checkpointing (the default).
    #[must_use]
    pub fn without_state_file(mut self) -> Self {
        self.state_file = None;
        self.state_file_c = None;
        self
    }

    /// The checkpoint setting, `None` when checkpointing is disabled.
    #[must_use]
    pub fn state_file(&self) -> Option<&QuantizeStateFile> {
        self.state_file.as_ref()
    }

    /// Sets a closure that llama.cpp polls while quantizing. When it returns `true`,
    /// quantization stops and [`model_quantize`] returns [`QuantizeError::Failed`].
    ///
    /// The closure is never called from two threads at once. A panic in the closure is caught
    /// and counts as an abort request.
    #[must_use]
    pub fn with_abort_callback(mut self, callback: impl FnMut() -> bool + Send + 'static) -> Self {
        let callback: Box<AbortFn> = Box::new(callback);
        self.abort_callback = Some(AbortCallback(Arc::new(Mutex::new(callback))));
        self
    }

    /// Removes the abort callback.
    #[must_use]
    pub fn without_abort_callback(mut self) -> Self {
        self.abort_callback = None;
        self
    }

    /// Whether an abort callback is set.
    #[must_use]
    pub fn has_abort_callback(&self) -> bool {
        self.abort_callback.is_some()
    }
}

// ---------------------------------------------------------------------------------------------
// Raw parameters
// ---------------------------------------------------------------------------------------------

/// The C parameter struct together with the arrays it points to.
///
/// The arrays live on the heap, so moving this value does not invalidate the pointers. The
/// lifetime ties it to the [`QuantizeParams`] that owns the data the arrays point into.
pub(crate) struct RawQuantizeParams<'p> {
    params: llama_cpp_sys_2::llama_model_quantize_params,
    // The vectors below are never read: they own the arrays that `params` points to.
    _imatrix: Vec<llama_cpp_sys_2::llama_model_imatrix_data>,
    _activations: Vec<llama_cpp_sys_2::llama_model_imatrix_data>,
    _statistics: Vec<llama_cpp_sys_2::llama_model_imatrix_data>,
    _dkl_probes: Vec<llama_cpp_sys_2::llama_model_probe_data>,
    _stats_schema: Vec<*const c_char>,
    _kv_overrides: Vec<llama_cpp_sys_2::llama_model_kv_override>,
    _tt_overrides: Vec<llama_cpp_sys_2::llama_model_tensor_override>,
    _prune_layers: Vec<i32>,
    _target_exclude: Vec<llama_cpp_sys_2::ggml_type>,
    source: PhantomData<&'p QuantizeParams>,
}

fn imatrix_array(entries: &[QuantizeTensorData]) -> Vec<llama_cpp_sys_2::llama_model_imatrix_data> {
    if entries.is_empty() {
        return Vec::new();
    }
    entries
        .iter()
        .map(|entry| llama_cpp_sys_2::llama_model_imatrix_data {
            name: entry.name.as_ptr(),
            data: entry.data.as_ptr(),
            size: entry.data.len(),
        })
        // the sentinel is an entry without a name
        .chain(std::iter::once(llama_cpp_sys_2::llama_model_imatrix_data {
            name: std::ptr::null(),
            data: std::ptr::null(),
            size: 0,
        }))
        .collect()
}

fn array_ptr<T>(array: &[T]) -> *const T {
    if array.is_empty() {
        std::ptr::null()
    } else {
        array.as_ptr()
    }
}

impl<'p> RawQuantizeParams<'p> {
    /// Builds the C parameters. Empty collections become null pointers, which is how
    /// llama.cpp sees an absent input.
    pub(crate) fn new(source: &'p QuantizeParams) -> Self {
        use llama_cpp_sys_2 as sys;

        let imatrix = imatrix_array(&source.imatrix);
        let activations = imatrix_array(&source.activations);
        let statistics = imatrix_array(&source.statistics);

        // sentinel: an entry without a name
        let dkl_probes: Vec<sys::llama_model_probe_data> = if source.dkl_probes.is_empty() {
            Vec::new()
        } else {
            source
                .dkl_probes
                .iter()
                .map(|probe| sys::llama_model_probe_data {
                    name: probe.name.as_ptr(),
                    type_: sys::ggml_type::from(probe.ty),
                    dkl: probe.dkl,
                })
                .chain(std::iter::once(sys::llama_model_probe_data {
                    name: std::ptr::null(),
                    type_: 0,
                    dkl: 0.0,
                }))
                .collect()
        };

        // sentinel: a null pointer
        let stats_schema: Vec<*const c_char> = if source.stats_schema.is_empty() {
            Vec::new()
        } else {
            source
                .stats_schema
                .iter()
                .map(|name| name.as_ptr())
                .chain(std::iter::once(std::ptr::null()))
                .collect()
        };

        // sentinel: an entry with an empty key
        let kv_overrides: Vec<sys::llama_model_kv_override> = if source.kv_overrides.is_empty() {
            Vec::new()
        } else {
            let mut entries: Vec<_> = source
                .kv_overrides
                .iter()
                .map(|(key, value)| {
                    let mut raw_key = [0 as c_char; KV_KEY_CAPACITY];
                    // the key was checked to be shorter than the field when it was set
                    for (dst, src) in raw_key.iter_mut().zip(key.as_bytes()) {
                        #[allow(clippy::cast_possible_wrap)]
                        {
                            *dst = *src as c_char;
                        }
                    }
                    sys::llama_model_kv_override {
                        tag: value.tag(),
                        key: raw_key,
                        __bindgen_anon_1: value.value(),
                    }
                })
                .collect();
            entries.push(sys::llama_model_kv_override {
                tag: 0,
                key: [0; KV_KEY_CAPACITY],
                __bindgen_anon_1: sys::llama_model_kv_override__bindgen_ty_1 { val_i64: 0 },
            });
            entries
        };

        // sentinel: an entry with a null pattern
        let tt_overrides: Vec<sys::llama_model_tensor_override> =
            if source.tensor_type_overrides.is_empty() {
                Vec::new()
            } else {
                source
                    .tensor_type_overrides
                    .iter()
                    .map(|(pattern, ty)| sys::llama_model_tensor_override {
                        pattern: pattern.as_ptr(),
                        type_: sys::ggml_type::from(*ty),
                    })
                    .chain(std::iter::once(sys::llama_model_tensor_override {
                        pattern: std::ptr::null(),
                        type_: 0,
                    }))
                    .collect()
            };

        // sentinel: -1
        let prune_layers: Vec<i32> = if source.prune_layers.is_empty() {
            Vec::new()
        } else {
            source
                .prune_layers
                .iter()
                .copied()
                .chain(std::iter::once(-1))
                .collect()
        };

        // sentinel: GGML_TYPE_COUNT
        let target_exclude: Vec<sys::ggml_type> = if source.target_exclude.is_empty() {
            Vec::new()
        } else {
            source
                .target_exclude
                .iter()
                .map(|ty| sys::ggml_type::from(*ty))
                .chain(std::iter::once(sys::GGML_TYPE_COUNT))
                .collect()
        };

        let mut params = unsafe { sys::llama_model_quantize_default_params() };
        params.nthread = source.nthread;
        params.ftype = sys::llama_ftype::from(source.ftype);
        params.output_tensor_type = source
            .output_tensor_type
            .map_or(sys::GGML_TYPE_COUNT, sys::ggml_type::from);
        params.token_embedding_type = source
            .token_embedding_type
            .map_or(sys::GGML_TYPE_COUNT, sys::ggml_type::from);
        params.allow_requantize = source.allow_requantize;
        params.quantize_output_tensor = source.quantize_output_tensor;
        params.only_copy = source.only_copy;
        params.pure_ = source.pure;
        params.keep_split = source.keep_split;
        params.dry_run = source.dry_run;
        params.max_buf_size = source.max_buf_size;
        params.target_bpw = source.target_bpw.unwrap_or(-1.0);
        params.target_size = source.target_size.unwrap_or(-1);
        params.imatrix = array_ptr(&imatrix);
        params.activations = array_ptr(&activations);
        params.statistics = array_ptr(&statistics);
        params.dkl_probes = array_ptr(&dkl_probes);
        params.stats_schema = array_ptr(&stats_schema);
        params.kv_overrides = array_ptr(&kv_overrides);
        params.tt_overrides = array_ptr(&tt_overrides);
        params.prune_layers = array_ptr(&prune_layers);
        params.target_exclude = array_ptr(&target_exclude);
        // absent: null, default name: "", otherwise the path
        params.state_file = source
            .state_file_c
            .as_ref()
            .map_or(std::ptr::null(), |path| path.as_ptr());
        if let Some(callback) = &source.abort_callback {
            params.abort_callback = Some(abort_trampoline);
            params.abort_callback_data = Arc::as_ptr(&callback.0).cast::<c_void>().cast_mut();
        } else {
            params.abort_callback = None;
            params.abort_callback_data = std::ptr::null_mut();
        }

        Self {
            params,
            _imatrix: imatrix,
            _activations: activations,
            _statistics: statistics,
            _dkl_probes: dkl_probes,
            _stats_schema: stats_schema,
            _kv_overrides: kv_overrides,
            _tt_overrides: tt_overrides,
            _prune_layers: prune_layers,
            _target_exclude: target_exclude,
            source: PhantomData,
        }
    }

    /// The C parameter struct. Valid as long as `self` is alive.
    pub(crate) fn as_raw(&self) -> &llama_cpp_sys_2::llama_model_quantize_params {
        &self.params
    }
}

// ---------------------------------------------------------------------------------------------
// model_quantize
// ---------------------------------------------------------------------------------------------

fn path_to_cstring(path: &Path) -> Result<CString, QuantizeError> {
    let path = path
        .to_str()
        .ok_or(QuantizeError::InvalidValue("path is not valid UTF-8"))?;
    Ok(CString::new(path)?)
}

/// Quantizes the GGUF file `input` into `output`.
///
/// With [`QuantizeParams::with_dry_run`] no output is written.
///
/// # Errors
///
/// - [`QuantizeError::NulError`] or [`QuantizeError::InvalidValue`] if a path cannot be passed
///   to C. Nothing has been done at that point.
/// - [`QuantizeError::Failed`] if llama.cpp reports an error, for example when the input does
///   not exist or the abort callback requested a stop.
///
/// ```no_run
/// use llama_cpp_2::quantize::{model_quantize, LlamaFtype, QuantizeParams};
/// use std::path::Path;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Estimate the result without writing a file.
/// let params = QuantizeParams::default()
///     .with_ftype(LlamaFtype::MostlyQ5KM)
///     .with_dry_run(true);
/// model_quantize(Path::new("model.gguf"), Path::new("unused.gguf"), &params)?;
/// # Ok(())
/// # }
/// ```
pub fn model_quantize(
    input: &Path,
    output: &Path,
    params: &QuantizeParams,
) -> Result<(), QuantizeError> {
    let input = path_to_cstring(input)?;
    let output = path_to_cstring(output)?;
    let raw = RawQuantizeParams::new(params);
    let status = unsafe {
        llama_cpp_sys_2::llama_model_quantize(input.as_ptr(), output.as_ptr(), raw.as_raw())
    };
    if status == 0 {
        Ok(())
    } else {
        Err(QuantizeError::Failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llama_cpp_sys_2 as sys;

    static_assertions::assert_impl_all!(QuantizeParams: Send, Sync, Clone);

    const ALL_FTYPES: &[sys::llama_ftype] = &[
        sys::LLAMA_FTYPE_ALL_F32,
        sys::LLAMA_FTYPE_MOSTLY_F16,
        sys::LLAMA_FTYPE_MOSTLY_Q4_0,
        sys::LLAMA_FTYPE_MOSTLY_Q4_1,
        sys::LLAMA_FTYPE_MOSTLY_Q8_0,
        sys::LLAMA_FTYPE_MOSTLY_Q5_0,
        sys::LLAMA_FTYPE_MOSTLY_Q5_1,
        sys::LLAMA_FTYPE_MOSTLY_Q2_K,
        sys::LLAMA_FTYPE_MOSTLY_Q3_K_S,
        sys::LLAMA_FTYPE_MOSTLY_Q3_K_M,
        sys::LLAMA_FTYPE_MOSTLY_Q3_K_L,
        sys::LLAMA_FTYPE_MOSTLY_Q4_K_S,
        sys::LLAMA_FTYPE_MOSTLY_Q4_K_M,
        sys::LLAMA_FTYPE_MOSTLY_Q5_K_S,
        sys::LLAMA_FTYPE_MOSTLY_Q5_K_M,
        sys::LLAMA_FTYPE_MOSTLY_Q6_K,
        sys::LLAMA_FTYPE_MOSTLY_IQ2_XXS,
        sys::LLAMA_FTYPE_MOSTLY_IQ2_XS,
        sys::LLAMA_FTYPE_MOSTLY_Q2_K_S,
        sys::LLAMA_FTYPE_MOSTLY_IQ3_XS,
        sys::LLAMA_FTYPE_MOSTLY_IQ3_XXS,
        sys::LLAMA_FTYPE_MOSTLY_IQ1_S,
        sys::LLAMA_FTYPE_MOSTLY_IQ4_NL,
        sys::LLAMA_FTYPE_MOSTLY_IQ3_S,
        sys::LLAMA_FTYPE_MOSTLY_IQ3_M,
        sys::LLAMA_FTYPE_MOSTLY_IQ2_S,
        sys::LLAMA_FTYPE_MOSTLY_IQ2_M,
        sys::LLAMA_FTYPE_MOSTLY_IQ4_XS,
        sys::LLAMA_FTYPE_MOSTLY_IQ1_M,
        sys::LLAMA_FTYPE_MOSTLY_BF16,
        sys::LLAMA_FTYPE_MOSTLY_TQ1_0,
        sys::LLAMA_FTYPE_MOSTLY_TQ2_0,
        sys::LLAMA_FTYPE_MOSTLY_MXFP4_MOE,
        sys::LLAMA_FTYPE_MOSTLY_NVFP4,
        sys::LLAMA_FTYPE_MOSTLY_Q1_0,
        sys::LLAMA_FTYPE_MOSTLY_Q2_0,
        sys::LLAMA_FTYPE_MOSTLY_F8_E4M3,
        sys::LLAMA_FTYPE_MOSTLY_PTQ1_0,
        sys::LLAMA_FTYPE_GUESSED,
    ];

    /// Every `GGML_TYPE_*` constant the vendored `ggml.h` defines, except `GGML_TYPE_COUNT`.
    const ALL_GGML_TYPES: &[sys::ggml_type] = &[
        sys::GGML_TYPE_F32,
        sys::GGML_TYPE_F16,
        sys::GGML_TYPE_Q4_0,
        sys::GGML_TYPE_Q4_1,
        sys::GGML_TYPE_Q5_0,
        sys::GGML_TYPE_Q5_1,
        sys::GGML_TYPE_Q8_0,
        sys::GGML_TYPE_Q8_1,
        sys::GGML_TYPE_Q2_K,
        sys::GGML_TYPE_Q3_K,
        sys::GGML_TYPE_Q4_K,
        sys::GGML_TYPE_Q5_K,
        sys::GGML_TYPE_Q6_K,
        sys::GGML_TYPE_Q8_K,
        sys::GGML_TYPE_IQ2_XXS,
        sys::GGML_TYPE_IQ2_XS,
        sys::GGML_TYPE_IQ3_XXS,
        sys::GGML_TYPE_IQ1_S,
        sys::GGML_TYPE_IQ4_NL,
        sys::GGML_TYPE_IQ3_S,
        sys::GGML_TYPE_IQ2_S,
        sys::GGML_TYPE_IQ4_XS,
        sys::GGML_TYPE_I8,
        sys::GGML_TYPE_I16,
        sys::GGML_TYPE_I32,
        sys::GGML_TYPE_I64,
        sys::GGML_TYPE_F64,
        sys::GGML_TYPE_IQ1_M,
        sys::GGML_TYPE_BF16,
        sys::GGML_TYPE_TQ1_0,
        sys::GGML_TYPE_TQ2_0,
        sys::GGML_TYPE_MXFP4,
        sys::GGML_TYPE_NVFP4,
        sys::GGML_TYPE_Q1_0,
        sys::GGML_TYPE_Q2_0,
        sys::GGML_TYPE_F8_E4M3,
        sys::GGML_TYPE_PTQ1_0,
    ];

    #[test]
    fn ftype_round_trips() {
        for &raw in ALL_FTYPES {
            let ftype = LlamaFtype::from(raw);
            assert!(!matches!(ftype, LlamaFtype::Unknown(_)), "{raw} is unknown");
            assert_eq!(sys::llama_ftype::from(ftype), raw);
        }
        let unknown = LlamaFtype::from(9999 as sys::llama_ftype);
        assert_eq!(unknown, LlamaFtype::Unknown(9999));
        assert_eq!(sys::llama_ftype::from(unknown), 9999);
    }

    /// "Name lookup"
    #[test]
    fn name_lookup() {
        let expected = unsafe {
            CStr::from_ptr(sys::llama_ftype_name(sys::LLAMA_FTYPE_MOSTLY_Q4_K_M))
                .to_str()
                .unwrap()
        };
        assert_eq!(LlamaFtype::MostlyQ4KM.name(), expected);
        assert!(!expected.is_empty());
    }

    /// "PTQ1_0 name lookup"
    #[test]
    fn ptq1_0_name_lookup() {
        let expected = unsafe {
            CStr::from_ptr(sys::llama_ftype_name(sys::LLAMA_FTYPE_MOSTLY_PTQ1_0))
                .to_str()
                .unwrap()
        };
        assert_eq!(LlamaFtype::MostlyPtq1_0.name(), expected);
        assert!(!expected.is_empty());
        assert_eq!(
            sys::ggml_type::from(GgmlType::Ptq1_0),
            sys::GGML_TYPE_PTQ1_0
        );
    }

    /// "Known type round trip"
    #[test]
    fn known_ggml_types_round_trip() {
        for &raw in ALL_GGML_TYPES {
            let ty = GgmlType::from(raw);
            assert!(!matches!(ty, GgmlType::Unknown(_)), "{raw} is unknown");
            assert_eq!(sys::ggml_type::from(ty), raw);
        }
        // Every value below GGML_TYPE_COUNT round-trips, and exactly the defined ones are known.
        let mut known = 0;
        for raw in 0..sys::GGML_TYPE_COUNT {
            let ty = GgmlType::from(raw);
            assert_eq!(sys::ggml_type::from(ty), raw);
            if !matches!(ty, GgmlType::Unknown(_)) {
                known += 1;
            }
        }
        assert_eq!(known, ALL_GGML_TYPES.len());
        assert!(matches!(
            GgmlType::from(sys::GGML_TYPE_COUNT),
            GgmlType::Unknown(_)
        ));
    }

    /// "Unrecognised tensor type"
    #[test]
    fn unrecognised_ggml_type() {
        let ty = GgmlType::from(1234 as sys::ggml_type);
        assert_eq!(ty, GgmlType::Unknown(1234));
        assert_eq!(sys::ggml_type::from(ty), 1234);
    }

    /// "Defaults inspected"
    #[test]
    fn defaults_inspected() {
        let params = QuantizeParams::default();
        assert_eq!(params.ftype(), LlamaFtype::MostlyQ8_0);
        assert!(params.quantize_output_tensor());
        assert!(!params.allow_requantize());
        assert_eq!(params.target_bpw(), None);
        assert_eq!(params.target_size(), None);
        assert_eq!(params.output_tensor_type(), None);
        assert_eq!(params.token_embedding_type(), None);
        assert_eq!(params.state_file(), None);
        assert!(!params.has_abort_callback());

        let upstream = unsafe { sys::llama_model_quantize_default_params() };
        assert_eq!(params.max_buf_size(), upstream.max_buf_size);
        assert_eq!(params.nthread(), upstream.nthread);
        assert!(params.imatrix().is_empty());
        assert!(params.kv_overrides().is_empty());
    }

    /// "Setters reflected in getters"
    #[test]
    fn setters_reflected_in_getters() {
        let params = QuantizeParams::default()
            .with_ftype(LlamaFtype::MostlyQ4KM)
            .with_nthread(8)
            .with_dry_run(true)
            .with_target_bpw(4.5)
            .with_target_size(1 << 30)
            .with_output_tensor_type(Some(GgmlType::Q6K))
            .with_token_embedding_type(Some(GgmlType::Q8_0))
            .with_allow_requantize(true)
            .with_quantize_output_tensor(false)
            .with_only_copy(true)
            .with_pure(true)
            .with_keep_split(true)
            .with_max_buf_size(1234);
        assert_eq!(params.ftype(), LlamaFtype::MostlyQ4KM);
        assert_eq!(params.nthread(), 8);
        assert!(params.dry_run());
        assert_eq!(params.target_bpw(), Some(4.5));
        assert_eq!(params.target_size(), Some(1 << 30));
        assert_eq!(params.output_tensor_type(), Some(GgmlType::Q6K));
        assert_eq!(params.token_embedding_type(), Some(GgmlType::Q8_0));
        assert!(params.allow_requantize());
        assert!(!params.quantize_output_tensor());
        assert!(params.only_copy());
        assert!(params.pure());
        assert!(params.keep_split());
        assert_eq!(params.max_buf_size(), 1234);

        let params = params.without_target_bpw().without_target_size();
        assert_eq!(params.target_bpw(), None);
        assert_eq!(params.target_size(), None);
    }

    /// Reads a NUL-terminated array of pointers back through the raw params.
    unsafe fn read_imatrix(ptr: *const sys::llama_model_imatrix_data) -> Vec<(String, Vec<f32>)> {
        let mut out = Vec::new();
        let mut cursor = ptr;
        unsafe {
            while !(*cursor).name.is_null() {
                let entry = *cursor;
                out.push((
                    CStr::from_ptr(entry.name).to_str().unwrap().to_owned(),
                    std::slice::from_raw_parts(entry.data, entry.size).to_vec(),
                ));
                cursor = cursor.add(1);
            }
        }
        out
    }

    /// "Builder outlives source data"
    #[test]
    fn builder_outlives_source_data() {
        let params = {
            let name = String::from("blk.0.attn_q.weight");
            let values: Vec<f32> = (0..64u16).map(f32::from).collect();
            let activation_name = String::from("blk.1.ffn_up.weight");
            let schema = vec![String::from("sum"), String::from("count")];
            let params = QuantizeParams::default()
                .with_imatrix([QuantizeTensorData::new(&name, values.clone()).unwrap()])
                .with_activations([
                    QuantizeTensorData::new(&activation_name, vec![1.0, 2.0]).unwrap()
                ])
                .with_stats_schema(&schema)
                .unwrap()
                .with_prune_layers(vec![3, 5])
                .with_target_exclude(vec![GgmlType::Q2K, GgmlType::Iq1S])
                .with_tensor_type_overrides(vec![(String::from("output.*"), GgmlType::Q8_0)])
                .unwrap()
                .with_kv_overrides(vec![(
                    String::from("general.name"),
                    ParamOverrideValue::Int(7),
                )])
                .unwrap();
            // the temporaries are dropped here
            drop((name, values, activation_name, schema));
            params
        };

        let raw = RawQuantizeParams::new(&params);
        let c = raw.as_raw();
        unsafe {
            let imatrix = read_imatrix(c.imatrix);
            assert_eq!(imatrix.len(), 1);
            assert_eq!(imatrix[0].0, "blk.0.attn_q.weight");
            assert_eq!(imatrix[0].1, (0..64u16).map(f32::from).collect::<Vec<_>>());

            let activations = read_imatrix(c.activations);
            assert_eq!(
                activations,
                vec![("blk.1.ffn_up.weight".to_owned(), vec![1.0, 2.0])]
            );

            // statistics were never set
            assert!(c.statistics.is_null());

            let mut schema = Vec::new();
            let mut cursor = c.stats_schema;
            while !(*cursor).is_null() {
                schema.push(CStr::from_ptr(*cursor).to_str().unwrap().to_owned());
                cursor = cursor.add(1);
            }
            assert_eq!(schema, ["sum", "count"]);

            let mut prune = Vec::new();
            let mut cursor = c.prune_layers;
            while *cursor != -1 {
                prune.push(*cursor);
                cursor = cursor.add(1);
            }
            assert_eq!(prune, [3, 5]);

            let mut exclude = Vec::new();
            let mut cursor = c.target_exclude;
            while *cursor != sys::GGML_TYPE_COUNT {
                exclude.push(*cursor);
                cursor = cursor.add(1);
            }
            assert_eq!(exclude, [sys::GGML_TYPE_Q2_K, sys::GGML_TYPE_IQ1_S]);

            assert!(!c.tt_overrides.is_null());
            let tt = *c.tt_overrides;
            assert_eq!(CStr::from_ptr(tt.pattern).to_str().unwrap(), "output.*");
            assert_eq!(tt.type_, sys::GGML_TYPE_Q8_0);
            assert!((*c.tt_overrides.add(1)).pattern.is_null());

            assert!(!c.kv_overrides.is_null());
            let kv = *c.kv_overrides;
            assert_eq!(
                CStr::from_ptr(kv.key.as_ptr()).to_str().unwrap(),
                "general.name"
            );
            assert_eq!(kv.tag, sys::LLAMA_KV_OVERRIDE_TYPE_INT);
            assert_eq!(kv.__bindgen_anon_1.val_i64, 7);
            assert_eq!((*c.kv_overrides.add(1)).key[0], 0);
        }
    }

    /// "Empty lists passed as absent"
    #[test]
    fn empty_lists_passed_as_absent() {
        // never set
        let defaults = QuantizeParams::default();
        // set to empty collections
        let emptied = QuantizeParams::default()
            .with_imatrix(Vec::new())
            .with_activations(Vec::new())
            .with_statistics(Vec::new())
            .with_stats_schema(Vec::<String>::new())
            .unwrap()
            .with_kv_overrides(Vec::<(String, ParamOverrideValue)>::new())
            .unwrap()
            .with_tensor_type_overrides(Vec::<(String, GgmlType)>::new())
            .unwrap()
            .with_target_exclude(Vec::new())
            .with_prune_layers(Vec::new());
        for params in [&defaults, &emptied] {
            let raw = RawQuantizeParams::new(params);
            let c = raw.as_raw();
            assert!(c.imatrix.is_null());
            assert!(c.activations.is_null());
            assert!(c.statistics.is_null());
            assert!(c.stats_schema.is_null());
            assert!(c.kv_overrides.is_null());
            assert!(c.tt_overrides.is_null());
            assert!(c.target_exclude.is_null());
            assert!(c.prune_layers.is_null());
        }
    }

    /// "Disabled by default"
    #[test]
    fn state_file_disabled_by_default() {
        let params = QuantizeParams::default();
        assert!(RawQuantizeParams::new(&params)
            .as_raw()
            .state_file
            .is_null());
        let params = params
            .with_state_file(QuantizeStateFile::DefaultName)
            .unwrap()
            .without_state_file();
        assert!(RawQuantizeParams::new(&params)
            .as_raw()
            .state_file
            .is_null());
    }

    /// "Default state file name"
    #[test]
    fn default_state_file_name() {
        let params = QuantizeParams::default()
            .with_state_file(QuantizeStateFile::DefaultName)
            .unwrap();
        let raw = RawQuantizeParams::new(&params);
        let ptr = raw.as_raw().state_file;
        assert!(!ptr.is_null());
        assert_eq!(unsafe { CStr::from_ptr(ptr) }.to_bytes(), b"");
    }

    /// "Explicit state file path"
    #[test]
    fn explicit_state_file_path() {
        let params = QuantizeParams::default()
            .with_state_file(QuantizeStateFile::Path("run.state".into()))
            .unwrap();
        let raw = RawQuantizeParams::new(&params);
        let ptr = raw.as_raw().state_file;
        assert_eq!(
            unsafe { CStr::from_ptr(ptr) }.to_str().unwrap(),
            "run.state"
        );
    }

    /// "Path with NUL"
    #[test]
    fn state_file_path_with_nul() {
        let result =
            QuantizeParams::default().with_state_file(QuantizeStateFile::Path("bad\0path".into()));
        assert!(matches!(result, Err(QuantizeError::NulError(_))));
    }

    #[test]
    fn kv_override_key_length_is_checked() {
        let long = "k".repeat(128);
        let result = QuantizeParams::default()
            .with_kv_overrides([(long.as_str(), ParamOverrideValue::Bool(true))]);
        assert!(matches!(
            result,
            Err(QuantizeError::KeyTooLong { len: 128 })
        ));
        let ok = "k".repeat(127);
        assert!(QuantizeParams::default()
            .with_kv_overrides([(ok.as_str(), ParamOverrideValue::Bool(true))])
            .is_ok());
    }

    fn call_trampoline(callback: &Mutex<Box<AbortFn>>) -> bool {
        let data = std::ptr::from_ref(callback).cast::<c_void>().cast_mut();
        unsafe { abort_trampoline(data) }
    }

    /// The trampoline reports the closure's result, and a panic counts as an abort.
    #[test]
    fn trampoline_results() {
        let yes: Mutex<Box<AbortFn>> = Mutex::new(Box::new(|| true));
        let no: Mutex<Box<AbortFn>> = Mutex::new(Box::new(|| false));
        assert!(call_trampoline(&yes));
        assert!(!call_trampoline(&no));

        let panics: Mutex<Box<AbortFn>> = Mutex::new(Box::new(|| panic!("boom")));
        assert!(call_trampoline(&panics));
        // the panic poisoned the lock: later calls abort as well
        assert!(call_trampoline(&panics));
    }

    #[test]
    fn abort_callback_is_wired_into_raw_params() {
        let params = QuantizeParams::default().with_abort_callback(|| true);
        let raw = RawQuantizeParams::new(&params);
        let c = raw.as_raw();
        let callback = c.abort_callback.expect("callback set");
        assert!(unsafe { callback(c.abort_callback_data) });

        let params = QuantizeParams::default();
        let raw = RawQuantizeParams::new(&params);
        assert!(raw.as_raw().abort_callback.is_none());
    }

    /// "Missing input file"
    #[test]
    fn missing_input_file() {
        let dir = std::env::temp_dir();
        let result = model_quantize(
            &dir.join("llama-cpp-2-no-such-input.gguf"),
            &dir.join("llama-cpp-2-no-such-output.gguf"),
            &QuantizeParams::default(),
        );
        assert_eq!(result, Err(QuantizeError::Failed));
    }

    #[test]
    fn paths_with_nul_are_rejected_before_any_work() {
        let result = model_quantize(
            Path::new("in\0.gguf"),
            Path::new("out.gguf"),
            &QuantizeParams::default(),
        );
        assert!(matches!(result, Err(QuantizeError::NulError(_))));
    }

    fn model_for_quantize() -> PathBuf {
        crate::test_env::model_path()
    }

    /// "Successful dry run"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn successful_dry_run() {
        let input = model_for_quantize();
        let output =
            std::env::temp_dir().join(format!("llama-cpp-2-dry-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&output);
        let params = QuantizeParams::default()
            .with_ftype(LlamaFtype::MostlyQ4KM)
            .with_allow_requantize(true)
            .with_dry_run(true);
        model_quantize(&input, &output, &params).expect("dry run succeeds");
        assert!(!output.exists(), "a dry run must not write the output file");
    }

    /// "Abort requested"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn abort_requested() {
        let input = model_for_quantize();
        let output =
            std::env::temp_dir().join(format!("llama-cpp-2-abort-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&output);
        let params = QuantizeParams::default()
            .with_ftype(LlamaFtype::MostlyQ4_0)
            .with_allow_requantize(true)
            .with_abort_callback(|| true);
        assert_eq!(
            model_quantize(&input, &output, &params),
            Err(QuantizeError::Failed)
        );
        let _ = std::fs::remove_file(&output);
    }

    /// "Panicking callback"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn panicking_callback() {
        let input = model_for_quantize();
        let output =
            std::env::temp_dir().join(format!("llama-cpp-2-panic-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&output);
        let params = QuantizeParams::default()
            .with_ftype(LlamaFtype::MostlyQ4_0)
            .with_allow_requantize(true)
            .with_abort_callback(|| panic!("callback panics"));
        assert_eq!(
            model_quantize(&input, &output, &params),
            Err(QuantizeError::Failed)
        );
        let _ = std::fs::remove_file(&output);
    }

    /// "Rows passed to the vendored library"
    #[test]
    fn dkl_probe_rows_are_passed_to_the_vendored_library() {
        let params = QuantizeParams::default().with_dkl_probes([
            DklProbe::new("blk.0.attn_q.weight", GgmlType::Q4K, 0.25).unwrap(),
            DklProbe::new("blk.1.ffn_up.weight", GgmlType::Q6K, 0.5).unwrap(),
        ]);
        assert_eq!(params.dkl_probes().len(), 2);
        let raw = RawQuantizeParams::new(&params);
        let ptr = raw.as_raw().dkl_probes;
        assert!(!ptr.is_null());
        let rows = unsafe { std::slice::from_raw_parts(ptr, 3) };
        assert_eq!(
            unsafe { CStr::from_ptr(rows[0].name) }.to_str().unwrap(),
            "blk.0.attn_q.weight"
        );
        assert_eq!(rows[0].type_, sys::ggml_type::from(GgmlType::Q4K));
        assert_eq!(rows[0].dkl, 0.25);
        assert_eq!(
            unsafe { CStr::from_ptr(rows[1].name) }.to_str().unwrap(),
            "blk.1.ffn_up.weight"
        );
        assert_eq!(rows[1].type_, sys::ggml_type::from(GgmlType::Q6K));
        assert_eq!(rows[1].dkl, 0.5);
        assert!(
            rows[2].name.is_null(),
            "the list ends with a null-name entry"
        );
    }

    /// "Empty list passed as absent"
    #[test]
    fn empty_dkl_probe_list_is_passed_as_absent() {
        let params = QuantizeParams::default();
        assert!(RawQuantizeParams::new(&params)
            .as_raw()
            .dkl_probes
            .is_null());
        let params = params.with_dkl_probes(Vec::new());
        assert!(RawQuantizeParams::new(&params)
            .as_raw()
            .dkl_probes
            .is_null());
    }

    /// "Name with NUL"
    #[test]
    fn dkl_probe_name_with_nul_is_rejected() {
        let result = DklProbe::new("blk.0\0.weight", GgmlType::Q4K, 0.1);
        assert!(matches!(result, Err(QuantizeError::NulError(_))));
    }

    /// "Repeated row"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn repeated_dkl_probe_row_fails() {
        let input = model_for_quantize();
        let output =
            std::env::temp_dir().join(format!("llama-cpp-2-dkl-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&output);
        let row = || DklProbe::new("blk.0.attn_q.weight", GgmlType::Q4K, 0.25).unwrap();
        let params = QuantizeParams::default()
            .with_ftype(LlamaFtype::MostlyQ4KM)
            .with_allow_requantize(true)
            .with_target_bpw(4.5)
            .with_dry_run(true)
            .with_dkl_probes([row(), row()]);
        assert_eq!(
            model_quantize(&input, &output, &params),
            Err(QuantizeError::Failed)
        );
        let _ = std::fs::remove_file(&output);
    }
}
