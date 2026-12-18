//! A safe wrapper around `llama_model`.
use std::ffi::{c_char, CStr, CString};
use std::os::raw::c_int;
use std::path::Path;
use std::str::Utf8Error;

use crate::context::params::LlamaContextParams;
use crate::context::LlamaContext;
use crate::llama_backend::LlamaBackend;
use crate::model::params::LlamaModelParams;
use crate::ptr::Ptr;
use crate::sampling::LlamaSampler;
use crate::token::LlamaToken;
use crate::vocab::LlamaVocab;
use crate::{
    ApplyChatTemplateError, ChatTemplateError, LlamaContextLoadError, LlamaLoraAdapterInitError,
    LlamaModelLoadError, MetaValError, NewLlamaChatMessageError,
};

pub mod params;
// For backwards compat.
pub use crate::vocab::{LlamaTokenTypeFromIntError, VocabType};

/// A safe wrapper around `llama_model`.
#[derive(Debug)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LlamaModel {
    pub(crate) model: Ptr<llama_cpp_sys_2::llama_model>,
}

// SAFETY: The model is immutable except for methods where it's passed as `&mut`.
//
// FIXME(madsmtm): Apart from `llama_init_from_model`, which mutates.
unsafe impl Send for LlamaModel {}
// SAFETY: Same as above.
unsafe impl Sync for LlamaModel {}

/// A safe wrapper around `llama_lora_adapter`.
#[derive(Debug)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LlamaLoraAdapter {
    pub(crate) lora_adapter: Ptr<llama_cpp_sys_2::llama_adapter_lora>,
}

// SAFETY: The lora is immutable.
unsafe impl Send for LlamaLoraAdapter {}
// SAFETY: Same as above.
unsafe impl Sync for LlamaLoraAdapter {}

/// A performance-friendly wrapper around [`LlamaModel::chat_template`] which is then
/// fed into [`LlamaModel::apply_chat_template`] to convert a list of messages into an LLM
/// prompt. Internally the template is stored as a `CString` to avoid round-trip conversions
/// within the FFI.
#[derive(Eq, PartialEq, Clone, PartialOrd, Ord, Hash)]
pub struct LlamaChatTemplate(CString);

impl LlamaChatTemplate {
    /// Create a new template from a string. This can either be the name of a llama.cpp [chat template](https://github.com/ggerganov/llama.cpp/blob/8a8c4ceb6050bd9392609114ca56ae6d26f5b8f5/src/llama-chat.cpp#L27-L61)
    /// like "chatml" or "llama3" or an actual Jinja template for llama.cpp to interpret.
    pub fn new(template: &str) -> Result<Self, std::ffi::NulError> {
        Ok(Self(CString::new(template)?))
    }

    /// Accesses the template as a c string reference.
    pub fn as_c_str(&self) -> &CStr {
        &self.0
    }

    /// Attempts to convert the `CString` into a Rust str reference.
    pub fn to_str(&self) -> Result<&str, Utf8Error> {
        self.0.to_str()
    }

    /// Convenience method to create an owned String.
    pub fn to_string(&self) -> Result<String, Utf8Error> {
        self.to_str().map(str::to_string)
    }
}

impl std::fmt::Debug for LlamaChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// A Safe wrapper around `llama_chat_message`
#[derive(Debug, Eq, PartialEq, Clone)]
pub struct LlamaChatMessage {
    role: CString,
    content: CString,
}

impl LlamaChatMessage {
    /// Create a new `LlamaChatMessage`
    ///
    /// # Errors
    /// If either of ``role`` or ``content`` contain null bytes.
    pub fn new(role: String, content: String) -> Result<Self, NewLlamaChatMessageError> {
        Ok(Self {
            role: CString::new(role)?,
            content: CString::new(content)?,
        })
    }
}

/// The RoPE type that's used within the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    /// Normal RoPE.
    Norm,
    /// Neox-style dimension interleave.
    NeoX,
    /// multi-section rotary embedding (MRoPE).
    MRope,
    /// Interleaved MRoPE.
    IMRope,
    /// Vision RoPE.
    Vision,
}

impl LlamaModel {
    /// Get the model's vocabulary.
    #[must_use]
    pub fn vocab(&self) -> LlamaVocab<'_> {
        let ptr = unsafe { llama_cpp_sys_2::llama_model_get_vocab(self.model.as_ptr()) };
        LlamaVocab::new(ptr).expect("model must have vocabulary")
    }

    /// get the number of tokens the model was trained on
    ///
    /// # Panics
    ///
    /// If the number of tokens the model was trained on does not fit into an `u32`. This should be impossible on most
    /// platforms due to llama.cpp returning a `c_int` (i32 on most platforms) which is almost certainly positive.
    #[must_use]
    pub fn n_ctx_train(&self) -> u32 {
        let n_ctx_train = unsafe { llama_cpp_sys_2::llama_model_n_ctx_train(self.model.as_ptr()) };
        u32::try_from(n_ctx_train).expect("n_ctx_train fits into an u32")
    }

    /// Get all tokens in the model.
    pub fn tokens(&self, decode_special: bool) -> impl Iterator<Item = (LlamaToken, Vec<u8>)> + '_ {
        let vocab = self.vocab();
        vocab.tokens().map(move |llama_token| {
            let bytes = vocab.token_to_piece(llama_token, decode_special, None);
            (llama_token, bytes)
        })
    }

    /// Get the decoder start token.
    #[must_use]
    pub fn decode_start_token(&self) -> LlamaToken {
        let token =
            unsafe { llama_cpp_sys_2::llama_model_decoder_start_token(self.model.as_ptr()) };
        LlamaToken(token)
    }

    /// The number of tokens the model was trained on.
    ///
    /// This returns a `c_int` for maximum compatibility. Most of the time it can be cast to an i32
    /// without issue.
    #[must_use]
    pub fn n_vocab(&self) -> i32 {
        self.vocab().n_tokens()
    }

    /// This returns a `c_int` for maximum compatibility. Most of the time it can be cast to an i32
    /// without issue.
    #[must_use]
    pub fn n_embd(&self) -> c_int {
        unsafe { llama_cpp_sys_2::llama_model_n_embd(self.model.as_ptr()) }
    }

    /// The DFlash draft head that the model loader detected.
    ///
    /// Returns [`DflashVariant::None`] for models that are not DFlash draft models, and
    /// [`DflashVariant::Unknown`] for a value from a newer llama.cpp that this crate does
    /// not know.
    #[must_use]
    pub fn dflash_variant(&self) -> DflashVariant {
        DflashVariant::from(unsafe {
            llama_cpp_sys_2::llama_model_dflash_variant(self.model.as_ptr())
        })
    }

    /// For a DFlash2 draft model: the number of candidate tokens the selector head keeps per
    /// block position from its logits.
    ///
    /// Returns 0 when the model has no selector head, which includes every model that is not
    /// a DFlash2 draft model.
    #[must_use]
    pub fn dflash_selector_top_k(&self) -> i32 {
        unsafe { llama_cpp_sys_2::llama_model_dflash_selector_top_k(self.model.as_ptr()) }
    }

    /// The model's *output* embedding width (`n_embd_out`). This is the width
    /// llama.cpp actually extracts embeddings at — `n_embd` and `n_embd_out`
    /// diverge when `{arch}.embedding_length_out` is present (deepstack models
    /// like qwen3vl). Returns a `c_int` for maximum compatibility.
    ///
    /// This is not the width of the hidden state that an MTP/NextN head reads; use
    /// [`Self::n_embd_nextn`] for that. Since llama.cpp `b13465` the two differ for
    /// hyper-connection models (qwen4exp, deepseek4), where `n_embd_out` is `n_embd`.
    #[must_use]
    pub fn n_embd_out(&self) -> c_int {
        unsafe { llama_cpp_sys_2::llama_model_n_embd_out(self.model.as_ptr()) }
    }

    /// Row width of the hidden state that an MTP/NextN head reads (`n_embd_nextn`), the
    /// rows of `llama_get_embeddings_nextn`.
    ///
    /// It equals [`Self::n_embd_out`] unless the model passes more than its output to the
    /// head: hyper-connection models (qwen4exp, deepseek4) pass all residual streams, so the
    /// width is a multiple of `n_embd`. An MTP draft model and its target must agree on it.
    #[must_use]
    pub fn n_embd_nextn(&self) -> c_int {
        unsafe { llama_cpp_sys_2::llama_model_n_embd_nextn(self.model.as_ptr()) }
    }

    /// The number of MTP/NextN prediction layers (`n_layer_nextn`, the
    /// `{arch}.nextn_predict_layers` metadata). 0 for a model without an MTP head.
    ///
    /// The value comes from the metadata, so it is the same whether or not the MTP layers
    /// were loaded ([`LlamaModelParams::with_load_mtp`](crate::model::params::LlamaModelParams::with_load_mtp)).
    #[must_use]
    pub fn n_layer_nextn(&self) -> u32 {
        u32::try_from(unsafe { llama_cpp_sys_2::llama_model_n_layer_nextn(self.model.as_ptr()) })
            .unwrap_or(0)
    }

    /// The number of experts of a mixture-of-experts model (`n_expert`). 0 for a dense model.
    ///
    /// llama.cpp reads this through its `src/llama-ext.h` staging header, which may change
    /// between releases.
    #[cfg(feature = "common")]
    #[must_use]
    pub fn n_expert(&self) -> u32 {
        u32::try_from(unsafe { llama_cpp_sys_2::llama_rs_model_n_expert(self.model.as_ptr()) })
            .unwrap_or(0)
    }

    /// The model's classification output width (`n_cls_out`, default 1) — the
    /// width of a RANK-pooled embeddings read (llama.h:1029).
    #[must_use]
    pub fn n_cls_out(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_model_n_cls_out(self.model.as_ptr()) }
    }

    /// Returns the total size of all the tensors in the model in bytes.
    pub fn size(&self) -> u64 {
        unsafe { llama_cpp_sys_2::llama_model_size(self.model.as_ptr()) }
    }

    /// Returns the bytes of the host tensors that are read on demand from the mapped file instead
    /// of being loaded (llama.cpp's lazy mode), as the vendored release computes it.
    ///
    /// This is a part of [`size`](Self::size), so it is never larger. It is 0 for a model that
    /// has no such tensors, for example one that is loaded with
    /// [`LlamaLazyMode::Off`](crate::model::params::LlamaLazyMode::Off).
    ///
    /// llama.cpp reads this through its `src/llama-ext.h` staging header, which may change
    /// between releases.
    #[cfg(feature = "common")]
    #[must_use]
    pub fn lazy_size(&self) -> u64 {
        unsafe { llama_cpp_sys_2::llama_rs_model_lazy_size(self.model.as_ptr()) }
    }

    /// Returns the number of parameters in the model.
    pub fn n_params(&self) -> u64 {
        unsafe { llama_cpp_sys_2::llama_model_n_params(self.model.as_ptr()) }
    }

    /// Returns whether the model is a recurrent network (Mamba, RWKV, etc)
    pub fn is_recurrent(&self) -> bool {
        unsafe { llama_cpp_sys_2::llama_model_is_recurrent(self.model.as_ptr()) }
    }

    /// Returns whether the model is a hybrid network (Jamba, Granite, Qwen3xx, etc)
    ///
    /// Hybrid models have both attention layers and recurrent/SSM layers.
    /// They require special handling for state checkpointing.
    pub fn is_hybrid(&self) -> bool {
        unsafe { llama_cpp_sys_2::llama_model_is_hybrid(self.model.as_ptr()) }
    }

    /// Returns the sliding-window attention size of the model, `0` when it has none.
    ///
    /// Wraps `llama_model_n_swa`.
    #[must_use]
    pub fn n_swa(&self) -> i32 {
        unsafe { llama_cpp_sys_2::llama_model_n_swa(self.model.as_ptr()) }
    }

    /// The number of layers that use sliding-window attention.
    ///
    /// This is 0 for a model without sliding-window attention (see [`Self::n_swa`], which is
    /// the window size), and never more than [`Self::n_layer`].
    #[must_use]
    pub fn n_layer_swa(&self) -> i32 {
        unsafe { llama_cpp_sys_2::llama_model_n_layer_swa(self.model.as_ptr()) }
    }

    /// Returns the number of layers within the model.
    pub fn n_layer(&self) -> u32 {
        // It's never possible for this to panic because while the API interface is defined as an int32_t,
        // the field it's accessing is a uint32_t.
        u32::try_from(unsafe { llama_cpp_sys_2::llama_model_n_layer(self.model.as_ptr()) }).unwrap()
    }

    /// Returns the number of attention heads within the model.
    pub fn n_head(&self) -> u32 {
        // It's never possible for this to panic because while the API interface is defined as an int32_t,
        // the field it's accessing is a uint32_t.
        u32::try_from(unsafe { llama_cpp_sys_2::llama_model_n_head(self.model.as_ptr()) }).unwrap()
    }

    /// Returns the number of KV attention heads.
    pub fn n_head_kv(&self) -> u32 {
        // It's never possible for this to panic because while the API interface is defined as an int32_t,
        // the field it's accessing is a uint32_t.
        u32::try_from(unsafe { llama_cpp_sys_2::llama_model_n_head_kv(self.model.as_ptr()) })
            .unwrap()
    }

    /// Get metadata value as a string by key name
    pub fn meta_val_str(&self, key: &str) -> Result<String, MetaValError> {
        let key_cstring = CString::new(key)?;
        let key_ptr = key_cstring.as_ptr();

        extract_meta_string(
            |buf_ptr, buf_len| unsafe {
                llama_cpp_sys_2::llama_model_meta_val_str(
                    self.model.as_ptr(),
                    key_ptr,
                    buf_ptr,
                    buf_len,
                )
            },
            256,
        )
    }

    /// Get the number of metadata key/value pairs
    pub fn meta_count(&self) -> i32 {
        unsafe { llama_cpp_sys_2::llama_model_meta_count(self.model.as_ptr()) }
    }

    /// Get metadata key name by index
    pub fn meta_key_by_index(&self, index: i32) -> Result<String, MetaValError> {
        extract_meta_string(
            |buf_ptr, buf_len| unsafe {
                llama_cpp_sys_2::llama_model_meta_key_by_index(
                    self.model.as_ptr(),
                    index,
                    buf_ptr,
                    buf_len,
                )
            },
            256,
        )
    }

    /// Get metadata value as a string by index
    pub fn meta_val_str_by_index(&self, index: i32) -> Result<String, MetaValError> {
        extract_meta_string(
            |buf_ptr, buf_len| unsafe {
                llama_cpp_sys_2::llama_model_meta_val_str_by_index(
                    self.model.as_ptr(),
                    index,
                    buf_ptr,
                    buf_len,
                )
            },
            256,
        )
    }

    /// Returns the rope type of the model.
    pub fn rope_type(&self) -> Option<RopeType> {
        match unsafe { llama_cpp_sys_2::llama_model_rope_type(self.model.as_ptr()) } {
            llama_cpp_sys_2::LLAMA_ROPE_TYPE_NONE => None,
            llama_cpp_sys_2::LLAMA_ROPE_TYPE_NORM => Some(RopeType::Norm),
            llama_cpp_sys_2::LLAMA_ROPE_TYPE_NEOX => Some(RopeType::NeoX),
            llama_cpp_sys_2::LLAMA_ROPE_TYPE_MROPE => Some(RopeType::MRope),
            llama_cpp_sys_2::LLAMA_ROPE_TYPE_IMROPE => Some(RopeType::IMRope),
            llama_cpp_sys_2::LLAMA_ROPE_TYPE_VISION => Some(RopeType::Vision),
            rope_type => {
                tracing::error!(rope_type = rope_type, "Unexpected rope type from llama.cpp");
                None
            }
        }
    }

    /// Get chat template from model by name. If the name parameter is None, the default chat template will be returned.
    ///
    /// You supply this into [`Self::apply_chat_template`] to get back a string with the appropriate template
    /// substitution applied to convert a list of messages into a prompt the LLM can use to complete
    /// the chat.
    ///
    /// You could also use an external jinja parser, like [minijinja](https://github.com/mitsuhiko/minijinja),
    /// to parse jinja templates not supported by the llama.cpp template engine.
    ///
    /// # Errors
    ///
    /// * If the model has no chat template by that name
    /// * If the chat template is not a valid [`CString`].
    pub fn chat_template(
        &self,
        name: Option<&str>,
    ) -> Result<LlamaChatTemplate, ChatTemplateError> {
        let name_cstr = name.map(CString::new);
        let name_ptr = match name_cstr {
            Some(Ok(name)) => name.as_ptr(),
            _ => std::ptr::null(),
        };
        let result =
            unsafe { llama_cpp_sys_2::llama_model_chat_template(self.model.as_ptr(), name_ptr) };

        // Convert result to Rust String if not null
        if result.is_null() {
            Err(ChatTemplateError::MissingTemplate)
        } else {
            let chat_template_cstr = unsafe { CStr::from_ptr(result) };
            let chat_template = CString::new(chat_template_cstr.to_bytes())?;
            Ok(LlamaChatTemplate(chat_template))
        }
    }

    /// Loads a model from a file.
    ///
    /// # Errors
    ///
    /// See [`LlamaModelLoadError`] for more information.
    #[tracing::instrument(skip_all, fields(params))]
    pub fn load_from_file(
        _: &LlamaBackend,
        path: impl AsRef<Path>,
        params: &LlamaModelParams,
    ) -> Result<Self, LlamaModelLoadError> {
        let path = path.as_ref();
        debug_assert!(Path::new(path).exists(), "{path:?} does not exist");
        let path = path
            .to_str()
            .ok_or(LlamaModelLoadError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let llama_model =
            unsafe { llama_cpp_sys_2::llama_model_load_from_file(cstr.as_ptr(), params.params) };

        let model = Ptr::new(llama_model).ok_or(LlamaModelLoadError::NullResult)?;

        tracing::debug!(?path, "Loaded model");
        Ok(LlamaModel { model })
    }

    /// Loads a model from an ordered list of files.
    ///
    /// Use this for a split model whose files do not follow the
    /// `<name>-00001-of-0000N.gguf` naming, or to load a model together with extra GGUF files
    /// (llama.cpp's `--shard`). The paths must be in the order llama.cpp expects, and llama.cpp
    /// checks that together they make up one consistent model.
    ///
    /// # Errors
    ///
    /// See [`LlamaModelLoadError`]: an empty list is [`LlamaModelLoadError::NoPaths`], a path that
    /// does not exist is [`LlamaModelLoadError::PathNotFound`], and a set of files llama.cpp
    /// rejects is [`LlamaModelLoadError::NullResult`].
    #[tracing::instrument(skip_all, fields(params))]
    pub fn load_from_splits<P: AsRef<Path>>(
        _: &LlamaBackend,
        paths: &[P],
        params: &LlamaModelParams,
    ) -> Result<Self, LlamaModelLoadError> {
        if paths.is_empty() {
            return Err(LlamaModelLoadError::NoPaths);
        }
        let mut cstrings = Vec::with_capacity(paths.len());
        for path in paths {
            let path = path.as_ref();
            if !path.exists() {
                return Err(LlamaModelLoadError::PathNotFound(path.to_path_buf()));
            }
            let path_str = path
                .to_str()
                .ok_or_else(|| LlamaModelLoadError::PathToStrError(path.to_path_buf()))?;
            cstrings.push(CString::new(path_str)?);
        }
        let mut ptrs: Vec<*const c_char> = cstrings.iter().map(|c| c.as_ptr()).collect();

        // SAFETY: `ptrs` holds `ptrs.len()` valid NUL-terminated strings that outlive the call.
        let llama_model = unsafe {
            llama_cpp_sys_2::llama_model_load_from_splits(
                ptrs.as_mut_ptr(),
                ptrs.len(),
                params.params,
            )
        };

        let model = Ptr::new(llama_model).ok_or(LlamaModelLoadError::NullResult)?;

        tracing::debug!(n_paths = paths.len(), "Loaded model from splits");
        Ok(LlamaModel { model })
    }

    /// Initializes a lora adapter from a file.
    ///
    /// # Errors
    ///
    /// See [`LlamaLoraAdapterInitError`] for more information.
    pub fn lora_adapter_init(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<LlamaLoraAdapter, LlamaLoraAdapterInitError> {
        let path = path.as_ref();
        debug_assert!(Path::new(path).exists(), "{path:?} does not exist");

        let path = path
            .to_str()
            .ok_or(LlamaLoraAdapterInitError::PathToStrError(
                path.to_path_buf(),
            ))?;

        let cstr = CString::new(path)?;
        let adapter = unsafe {
            llama_cpp_sys_2::llama_adapter_lora_init(self.model.as_mut_ptr(), cstr.as_ptr())
        };

        let adapter = Ptr::new(adapter).ok_or(LlamaLoraAdapterInitError::NullResult)?;

        tracing::debug!(?path, "Initialized lora adapter");
        Ok(LlamaLoraAdapter {
            lora_adapter: adapter,
        })
    }

    /// Create a new context from this model.
    ///
    /// # Errors
    ///
    /// There is many ways this can fail. See [`LlamaContextLoadError`] for more information.
    // we intentionally do not derive Copy on `LlamaContextParams` to allow llama.cpp to change the type to be non-trivially copyable.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_context<'a>(
        &'a self,
        _: &LlamaBackend,
        params: LlamaContextParams,
    ) -> Result<LlamaContext<'a>, LlamaContextLoadError> {
        let context_params = params.context_params;
        // Constructing multiple contexts from a model in parallel is actually
        // unsound, since `llama_init_from_model` mutates the model's
        // `n_ctx_train` in some cases:
        // <https://github.com/ggml-org/llama.cpp/blob/f45576aa86c07d60d346b469651a098a15cc4f81/src/llama-context.cpp#L3751>
        // FIXME(madsmtm): Make this sound!
        let context = unsafe {
            llama_cpp_sys_2::llama_init_from_model(self.model.as_mut_ptr_unsound(), context_params)
        };
        let context = Ptr::new(context).ok_or(LlamaContextLoadError::NullReturn)?;

        Ok(LlamaContext::new(context))
    }

    /// Create a new context bound to another context via llama.cpp's `ctx_other` field.
    ///
    /// This is required for MTP speculative decoding when the target model's
    /// architecture uses `LLM_ARCH_GEMMA4_ASSISTANT`, which asserts that the draft
    /// context references the target context so KV state can be shared.
    ///
    /// # Errors
    ///
    /// See [`LlamaContextLoadError`].
    #[allow(clippy::needless_pass_by_value)]

    /// Creates a new context with backend samplers attached for specific sequences.
    ///
    /// Ownership of the samplers is transferred to the context, ensuring they remain
    /// alive for the context's lifetime. Only samplers that support backend execution
    /// (greedy, dist, temp, top_k, top_p, min_p, logit_bias) will run on the backend.
    ///
    /// # Arguments
    ///
    /// * `params` - Context parameters
    /// * `samplers` - Iterator of `(seq_id, sampler)` pairs where sampler must be a chain
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let sampler = LlamaSampler::chain([
    ///     LlamaSampler::min_p(0.01, 64),
    ///     LlamaSampler::temp(0.1),
    ///     LlamaSampler::dist(42),
    /// ], false);
    ///
    /// let ctx = model.new_context_with_samplers(
    ///     &backend,
    ///     ctx_params,
    ///     [(0, sampler)],
    /// )?;
    /// ```
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_context_with_samplers<'a>(
        &'a self,
        _: &LlamaBackend,
        params: LlamaContextParams,
        samplers: impl IntoIterator<Item = (i32, LlamaSampler)>,
    ) -> Result<LlamaContext<'a>, LlamaContextLoadError> {
        let mut samplers: Vec<_> = samplers.into_iter().collect();
        let mut context_params = params.context_params;

        let mut sampler_configs: Vec<llama_cpp_sys_2::llama_sampler_seq_config> = samplers
            .iter_mut()
            .map(
                |(seq_id, sampler)| llama_cpp_sys_2::llama_sampler_seq_config {
                    seq_id: *seq_id,
                    sampler: sampler.sampler.as_mut_ptr(),
                },
            )
            .collect();

        if !sampler_configs.is_empty() {
            context_params.samplers = sampler_configs.as_mut_ptr();
            context_params.n_samplers = sampler_configs.len();
        }

        // Unsoundness: See `LlamaMode::new_context`.
        let context = unsafe {
            llama_cpp_sys_2::llama_init_from_model(self.model.as_mut_ptr_unsound(), context_params)
        };
        let context = Ptr::new(context).ok_or(LlamaContextLoadError::NullReturn)?;

        Ok(LlamaContext::with_samplers(context, samplers))
    }

    /// Apply the models chat template to some messages.
    /// See <https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template>
    ///
    /// Unlike the llama.cpp `apply_chat_template` which just randomly uses the ChatML template when given
    /// a null pointer for the template, this requires an explicit template to be specified. If you want to
    /// use "chatml", then just do `LlamaChatTemplate::new("chatml")` or any other model name or template
    /// string.
    ///
    /// Use [`Self::chat_template`] to retrieve the template baked into the model (this is the preferred
    /// mechanism as using the wrong chat template can result in really unexpected responses from the LLM).
    ///
    /// You probably want to set `add_ass` to true so that the generated template string ends with a the
    /// opening tag of the assistant. If you fail to leave a hanging chat tag, the model will likely generate
    /// one into the output and the output may also have unexpected output aside from that.
    ///
    /// # Errors
    /// There are many ways this can fail. See [`ApplyChatTemplateError`] for more information.
    #[tracing::instrument(skip_all)]
    pub fn apply_chat_template(
        &self,
        tmpl: &LlamaChatTemplate,
        chat: &[LlamaChatMessage],
        add_ass: bool,
    ) -> Result<String, ApplyChatTemplateError> {
        // Buffer is twice the length of messages per their recommendation
        let message_length = chat.iter().fold(0, |acc, c| {
            acc + c.role.to_bytes().len() + c.content.to_bytes().len()
        });
        let mut buff: Vec<u8> = vec![0; message_length * 2];

        // Build our llama_cpp_sys_2 chat messages
        let chat: Vec<llama_cpp_sys_2::llama_chat_message> = chat
            .iter()
            .map(|c| llama_cpp_sys_2::llama_chat_message {
                role: c.role.as_ptr(),
                content: c.content.as_ptr(),
            })
            .collect();

        let tmpl_ptr = tmpl.0.as_ptr();

        let res = unsafe {
            llama_cpp_sys_2::llama_chat_apply_template(
                tmpl_ptr,
                chat.as_ptr(),
                chat.len(),
                add_ass,
                buff.as_mut_ptr().cast::<c_char>(),
                buff.len().try_into().expect("Buffer size exceeds i32::MAX"),
            )
        };

        if res < 0 {
            return Err(ApplyChatTemplateError::FfiError(res));
        }

        if res > buff.len().try_into().expect("Buffer size exceeds i32::MAX") {
            buff.resize(res.try_into().expect("res is negative"), 0);

            let res = unsafe {
                llama_cpp_sys_2::llama_chat_apply_template(
                    tmpl_ptr,
                    chat.as_ptr(),
                    chat.len(),
                    add_ass,
                    buff.as_mut_ptr().cast::<c_char>(),
                    buff.len().try_into().expect("Buffer size exceeds i32::MAX"),
                )
            };
            if res < 0 {
                return Err(ApplyChatTemplateError::FfiError(res));
            }
            assert_eq!(Ok(res), buff.len().try_into());
        }
        buff.truncate(res.try_into().expect("res is negative"));
        Ok(String::from_utf8(buff)?)
    }
}

/// Generic helper function for extracting string values from the C API
/// This are specifically useful for the the metadata functions, where we pass in a buffer
/// to be populated by a string, not yet knowing if the buffer is large enough.
/// If the buffer was not large enough, we get the correct length back, which can be used to
/// construct a buffer of appropriate size.
fn extract_meta_string<F>(c_function: F, capacity: usize) -> Result<String, MetaValError>
where
    F: Fn(*mut c_char, usize) -> i32,
{
    let mut buffer = vec![0u8; capacity];

    // call the foreign function
    let result = c_function(buffer.as_mut_ptr().cast::<c_char>(), buffer.len());
    if result < 0 {
        return Err(MetaValError::NegativeReturn(result));
    }

    // check if the response fit in our buffer
    let returned_len = result as usize;
    if returned_len >= capacity {
        // buffer wasn't large enough, try again with the correct capacity.
        return extract_meta_string(c_function, returned_len + 1);
    }

    // verify null termination
    debug_assert_eq!(
        buffer.get(returned_len),
        Some(&0),
        "should end with null byte"
    );

    // resize, convert, and return
    buffer.truncate(returned_len);
    Ok(String::from_utf8(buffer)?)
}

impl Drop for LlamaModel {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::llama_model_free(self.model.as_mut_ptr()) }
    }
}

/// The head on the block of a DFlash draft model, as detected by the model loader.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum DflashVariant {
    /// Not a DFlash draft model.
    None,
    /// The original DFlash head.
    Dflash,
    /// The DFlash2 head, which has a selector (see [`LlamaModel::dflash_selector_top_k`]).
    Dflash2,
    /// The DSpark head.
    Dspark,
    /// The LiliCorr head.
    Lilicorr,
    /// A value from a llama.cpp version that this crate does not know.
    Unknown(i32),
}

/// Matching on [`DflashVariant`] needs a wildcard arm, because the enum is `#[non_exhaustive]`:
///
/// ```compile_fail,E0004
/// use llama_cpp_2::model::DflashVariant;
///
/// fn describe(v: DflashVariant) -> &'static str {
///     match v {
///         DflashVariant::None => "none",
///         DflashVariant::Dflash => "dflash",
///         DflashVariant::Dflash2 => "dflash2",
///         DflashVariant::Dspark => "dspark",
///         DflashVariant::Lilicorr => "lilicorr",
///         DflashVariant::Unknown(_) => "unknown",
///     }
/// }
/// ```
#[cfg(doctest)]
mod non_exhaustive_dflash_variant {}

impl From<llama_cpp_sys_2::llama_dflash_variant> for DflashVariant {
    #[allow(clippy::useless_conversion)]
    fn from(raw: llama_cpp_sys_2::llama_dflash_variant) -> Self {
        match raw {
            llama_cpp_sys_2::LLAMA_DFLASH_VARIANT_NONE => Self::None,
            llama_cpp_sys_2::LLAMA_DFLASH_VARIANT_DFLASH => Self::Dflash,
            llama_cpp_sys_2::LLAMA_DFLASH_VARIANT_DFLASH2 => Self::Dflash2,
            llama_cpp_sys_2::LLAMA_DFLASH_VARIANT_DSPARK => Self::Dspark,
            llama_cpp_sys_2::LLAMA_DFLASH_VARIANT_LILICORR => Self::Lilicorr,
            other => Self::Unknown(i32::from(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DflashVariant, LlamaModel};
    use crate::context::params::LlamaContextParams;
    use crate::gguf::GgufContext;
    use crate::test_env;
    use crate::LlamaModelLoadError;

    #[test]
    fn dflash_variant_known_values() {
        use llama_cpp_sys_2 as sys;
        assert_eq!(
            DflashVariant::from(sys::LLAMA_DFLASH_VARIANT_NONE),
            DflashVariant::None
        );
        assert_eq!(
            DflashVariant::from(sys::LLAMA_DFLASH_VARIANT_DFLASH),
            DflashVariant::Dflash
        );
        assert_eq!(
            DflashVariant::from(sys::LLAMA_DFLASH_VARIANT_DFLASH2),
            DflashVariant::Dflash2
        );
        assert_eq!(
            DflashVariant::from(sys::LLAMA_DFLASH_VARIANT_DSPARK),
            DflashVariant::Dspark
        );
        assert_eq!(
            DflashVariant::from(sys::LLAMA_DFLASH_VARIANT_LILICORR),
            DflashVariant::Lilicorr
        );
    }

    /// "Unrecognised upstream value"
    #[test]
    fn dflash_variant_unknown_value() {
        assert_eq!(
            DflashVariant::from(42 as llama_cpp_sys_2::llama_dflash_variant),
            DflashVariant::Unknown(42)
        );
    }

    /// "Count bounded by layer count", and "Model without sliding-window attention"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn n_layer_swa_is_bounded() {
        let model = test_env::load_model(&test_env::model_path());
        let n = model.n_layer_swa();
        let n_layer = i32::try_from(model.n_layer()).unwrap();
        assert!((0..=n_layer).contains(&n), "n_layer_swa = {n}");
        if model.n_swa() == 0 {
            assert_eq!(n, 0);
        } else {
            assert!(n > 0);
        }
    }

    /// "Ordinary model"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn dflash_variant_ordinary_model() {
        let model = test_env::load_model(&test_env::model_path());
        assert_eq!(model.dflash_variant(), DflashVariant::None);
    }

    /// "Model without selector head"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn dflash_selector_top_k_without_selector_head() {
        let model = test_env::load_model(&test_env::model_path());
        assert_eq!(model.dflash_selector_top_k(), 0);
    }

    /// "Load, create context, drop"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn load_create_context_drop() {
        let model = test_env::load_model(&test_env::model_path());
        let ctx = model
            .new_context(test_env::backend(), LlamaContextParams::default())
            .expect("context creation");
        assert!(ctx.n_ctx() > 0);
        drop(ctx);
        drop(model);
    }

    /// "Model dimension queries unchanged": compare with the GGUF metadata.
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn model_dimension_queries_unchanged() {
        let path = test_env::model_path();
        let gguf = GgufContext::from_file(&path).expect("readable gguf");
        let arch_idx = gguf.find_key("general.architecture");
        assert!(arch_idx >= 0, "general.architecture missing");
        let arch = gguf.val_str(arch_idx).expect("architecture string");

        let ctx_idx = gguf.find_key(&format!("{arch}.context_length"));
        let embd_idx = gguf.find_key(&format!("{arch}.embedding_length"));
        assert!(ctx_idx >= 0, "{arch}.context_length missing");
        assert!(embd_idx >= 0, "{arch}.embedding_length missing");

        let model = test_env::load_model(&path);
        assert_eq!(model.n_ctx_train(), gguf.val_u32(ctx_idx));
        assert_eq!(
            u32::try_from(model.n_embd()).unwrap(),
            gguf.val_u32(embd_idx)
        );
    }

    #[test]
    fn load_from_splits_rejects_an_empty_path_list() {
        let paths: [&str; 0] = [];
        let err = LlamaModel::load_from_splits(
            test_env::backend(),
            &paths,
            &crate::model::params::LlamaModelParams::default(),
        )
        .expect_err("an empty list cannot load");
        assert_eq!(err, LlamaModelLoadError::NoPaths);
    }

    #[test]
    fn load_from_splits_rejects_a_missing_path() {
        let err = LlamaModel::load_from_splits(
            test_env::backend(),
            &["/definitely/not/here/model-00001-of-00002.gguf"],
            &crate::model::params::LlamaModelParams::default(),
        )
        .expect_err("a missing file cannot load");
        assert!(matches!(err, LlamaModelLoadError::PathNotFound(_)));
    }

    /// Live: load a two-part split model from its part paths.
    #[test]
    #[ignore = "live: needs LLAMA_TEST_SPLIT_MODEL (part 1) and LLAMA_TEST_SPLIT_MODEL_PART2"]
    fn load_from_splits_live_two_part_model() {
        let part1 = test_env::require_path(test_env::SPLIT_MODEL);
        let part2 = test_env::require_path(test_env::SPLIT_MODEL_PART2);
        let model = LlamaModel::load_from_splits(
            test_env::backend(),
            &[part1, part2],
            &crate::model::params::LlamaModelParams::default(),
        )
        .expect("a two-part split model loads");
        assert!(model.n_vocab() > 0);
    }

    /// "Fit params with one model path"
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn fit_params_with_one_model_path() {
        use crate::model::params::LlamaModelParams;
        use std::ffi::CString;

        let _ = test_env::backend();
        let path = test_env::model_path();
        let cpath = CString::new(path.to_str().expect("utf8 path")).unwrap();
        let mut params = std::pin::pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let max_devices = unsafe { llama_cpp_sys_2::llama_max_devices() };
        let mut margins = vec![0usize; max_devices];
        let result = params
            .as_mut()
            .fit_params(
                &[cpath.as_c_str()],
                None,
                &mut cparams,
                &mut margins,
                512,
                llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
            )
            .expect("fit succeeds for a small model");
        assert!(result.n_ctx > 0);
    }

    /// "Model without on-demand tensors"
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn lazy_size_model_without_on_demand_tensors() {
        use crate::model::params::{LlamaLazyMode, LlamaModelParams};
        let model = LlamaModel::load_from_file(
            test_env::backend(),
            test_env::model_path(),
            &LlamaModelParams::default().with_lazy_mode(LlamaLazyMode::Off),
        )
        .expect("model loads");
        assert_eq!(model.lazy_size(), 0);
    }

    /// "Bounded by model size"
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn lazy_size_bounded_by_model_size() {
        let model = test_env::load_model(&test_env::model_path());
        assert!(model.lazy_size() <= model.size());
    }

    /// A model without an MTP head: no `NextN` layers, and the `NextN` width falls back to
    /// the output width.
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn nextn_width_without_mtp_head() {
        let model = test_env::load_model(&test_env::model_path());
        assert_eq!(model.n_layer_nextn(), 0);
        assert_eq!(model.n_embd_nextn(), model.n_embd_out());
    }

    /// A model with an MTP head reports its `NextN` layers whether or not they are loaded,
    /// and a `NextN` width that is a whole multiple of `n_embd`.
    #[test]
    #[ignore = "needs LLAMA_TEST_MTP_MODEL"]
    fn nextn_layers_and_width_with_mtp_head() {
        use crate::model::params::LlamaModelParams;
        let path = test_env::mtp_model_path();
        let without = test_env::load_model(&path);
        let with = LlamaModel::load_from_file(
            test_env::backend(),
            &path,
            &LlamaModelParams::default().with_load_mtp(true),
        )
        .expect("model loads with MTP layers");
        assert!(with.n_layer_nextn() > 0);
        assert_eq!(with.n_layer_nextn(), without.n_layer_nextn());
        let n_embd = with.n_embd();
        assert!(with.n_embd_nextn() >= n_embd);
        assert_eq!(with.n_embd_nextn() % n_embd, 0);
    }

    /// `n_expert` is 0 for a dense model.
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL (a dense model)"]
    fn n_expert_dense_model() {
        let model = test_env::load_model(&test_env::model_path());
        assert_eq!(model.n_expert(), 0);
    }

    /// `n_expert` matches the `{arch}.expert_count` metadata of a mixture-of-experts model.
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "needs LLAMA_TEST_MOE_MODEL"]
    fn n_expert_matches_metadata() {
        let model = test_env::load_model(&test_env::moe_model_path());
        let arch = model
            .meta_val_str("general.architecture")
            .expect("architecture");
        let count: u32 = model
            .meta_val_str(&format!("{arch}.expert_count"))
            .expect("expert_count")
            .trim()
            .parse()
            .expect("number");
        assert!(count > 0);
        assert_eq!(model.n_expert(), count);
    }
}
