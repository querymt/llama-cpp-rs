//! Safe wrapper around `llama_context`.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt::{Debug, Formatter};
use std::marker::PhantomData;
use std::num::NonZeroI32;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::NonNull;
use std::slice;
use std::sync::Mutex;

use crate::llama_batch::LlamaBatch;
use crate::model::{LlamaLoraAdapter, LlamaModel};
use crate::ptr::Ptr;
use crate::sampling::LlamaSampler;
use crate::timing::LlamaTimings;
use crate::token::data::LlamaTokenData;
use crate::token::data_array::LlamaTokenDataArray;
use crate::token::LlamaToken;
use crate::{
    DecodeError, EmbeddingsError, EmbeddingsSeqError, EncodeError, InvalidBatchReason,
    LlamaLoraAdapterRemoveError, LlamaLoraAdapterSetError,
};

pub mod kv_cache;
pub mod linked;
pub mod params;
pub mod session;

/// Safe wrapper around `llama_context`.
#[allow(clippy::module_name_repetitions)]
pub struct LlamaContext<'a> {
    pub(crate) context: Ptr<llama_cpp_sys_2::llama_context>,
    /// Backend samplers kept alive for the context's lifetime.
    _backend_samplers: Vec<(i32, LlamaSampler)>,
    /// The context internally holds a reference to the model, which can be
    /// retrieved with `llama_get_model`.
    model: PhantomData<&'a LlamaModel>,
    /// Some data in the context acts as-if behind a `Cell`, such as
    /// `t_start_us` and `n_eval`.
    data: PhantomData<Cell<()>>,
    /// Native batch reused by every `decode` / `encode` call. Created lazily on the first
    /// call, and freed in `Drop` before the context itself (the batch refers to the context's
    /// memory).
    batch_ext: Option<NonNull<llama_cpp_sys_2::llama_batch_ext>>,
    /// The closure registered with `llama_set_abort_callback`. llama.cpp holds a pointer to
    /// it, so it is boxed (stable address) and kept until it is replaced or the context is
    /// freed. `Drop` frees the context before the fields are dropped.
    abort_callback: Option<Box<Mutex<Box<AbortFn>>>>,
    /// How many native batches this context created (tests only).
    #[cfg(test)]
    batch_ext_creations: usize,
}

/// The closure type of [`LlamaContext::set_abort_callback`].
type AbortFn = dyn FnMut() -> bool + Send;

/// Called by llama.cpp (possibly from a backend worker thread) to poll for an abort request.
///
/// A panic in the user closure, or a lock poisoned by an earlier panic, counts as an abort
/// request: unwinding must not cross the FFI boundary.
///
/// # Safety
///
/// `data` must point to a live `Mutex<Box<AbortFn>>`.
unsafe extern "C" fn context_abort_trampoline(data: *mut c_void) -> bool {
    // SAFETY: guaranteed by the caller, see `LlamaContext::set_abort_callback`.
    let callback = unsafe { &*data.cast::<Mutex<Box<AbortFn>>>() };
    let Ok(mut guard) = callback.lock() else {
        return true;
    };
    catch_unwind(AssertUnwindSafe(|| (*guard)())).unwrap_or(true)
}

/// Which processing entry point a batch is submitted to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProcessKind {
    Decode,
    Encode,
}

/// Why [`LlamaContext::submit`] failed.
enum SubmitFailure {
    /// Rejected on the Rust side or while filling the native batch; llama.cpp did not run.
    Invalid(InvalidBatchReason),
    /// `llama_process` returned a non-zero code.
    Code(NonZeroI32),
}

impl From<SubmitFailure> for DecodeError {
    fn from(failure: SubmitFailure) -> Self {
        match failure {
            SubmitFailure::Invalid(reason) => DecodeError::InvalidBatch(reason),
            SubmitFailure::Code(code) => DecodeError::from(code),
        }
    }
}

impl From<SubmitFailure> for EncodeError {
    fn from(failure: SubmitFailure) -> Self {
        match failure {
            SubmitFailure::Invalid(reason) => EncodeError::InvalidBatch(reason),
            SubmitFailure::Code(code) => EncodeError::from(code),
        }
    }
}

// SAFETY: The context itself isn't inherently bound to any particular thread.
//
// A lot of operations mutate internal state though (`ctx->synchronize()`),
// which means that this cannot be `Sync`, see `synchronizable_ptr` below.
unsafe impl Send for LlamaContext<'_> {}

impl Debug for LlamaContext<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaContext")
            .field("context", &self.context)
            .finish()
    }
}

impl<'model> LlamaContext<'model> {
    pub(crate) fn new(llama_context: Ptr<llama_cpp_sys_2::llama_context>) -> Self {
        Self {
            context: llama_context,
            _backend_samplers: Vec::new(),
            model: PhantomData,
            data: PhantomData,
            batch_ext: None,
            abort_callback: None,
            #[cfg(test)]
            batch_ext_creations: 0,
        }
    }

    pub(crate) fn with_samplers(
        llama_context: Ptr<llama_cpp_sys_2::llama_context>,
        backend_samplers: Vec<(i32, LlamaSampler)>,
    ) -> Self {
        Self {
            context: llama_context,
            _backend_samplers: backend_samplers,
            model: PhantomData,
            data: PhantomData,
            batch_ext: None,
            abort_callback: None,
            #[cfg(test)]
            batch_ext_creations: 0,
        }
    }

    // FIXME(madsmtm): Somehow return `LlamaModel<'_>` here?
    fn model_ptr(&self) -> *const llama_cpp_sys_2::llama_model {
        unsafe { llama_cpp_sys_2::llama_get_model(self.context.as_ptr()) }
    }

    /// Gets the max number of logical tokens that can be submitted to decode. Must be greater than or equal to [`Self::n_ubatch`].
    #[must_use]
    pub fn n_batch(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_n_batch(self.context.as_ptr()) }
    }

    /// Gets the max number of physical tokens (hardware level) to decode in batch. Must be less than or equal to [`Self::n_batch`].
    #[must_use]
    pub fn n_ubatch(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_n_ubatch(self.context.as_ptr()) }
    }

    /// Gets the size of the context.
    #[must_use]
    pub fn n_ctx(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_n_ctx(self.context.as_ptr()) }
    }

    /// The number of positions one sequence can hold (`llama_n_ctx_seq`).
    ///
    /// With a unified KV cache this equals [`Self::n_ctx`]; otherwise the context is split
    /// evenly among [`Self::n_seq_max`] sequences. llama.cpp may also cap it at the model's
    /// training context, so it can be smaller than what was requested.
    #[must_use]
    pub fn n_ctx_seq(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_n_ctx_seq(self.context.as_ptr()) }
    }

    /// The maximum number of distinct sequences the context holds (`llama_n_seq_max`), as
    /// the context was created (llama.cpp may adjust the requested value).
    #[must_use]
    pub fn n_seq_max(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_n_seq_max(self.context.as_ptr()) }
    }

    /// The number of recurrent-state snapshots kept per sequence for rollback
    /// (`llama_n_rs_seq`), as the context was created. 0 means no rollback.
    ///
    /// llama.cpp derives the value for some context types (for example the draft context of
    /// MTP speculative decoding), so it can differ from
    /// [`LlamaContextParams::n_rs_seq`](crate::context::params::LlamaContextParams::n_rs_seq).
    #[must_use]
    pub fn n_rs_seq(&self) -> u32 {
        unsafe { llama_cpp_sys_2::llama_n_rs_seq(self.context.as_ptr()) }
    }

    /// Registers `callback`, which llama.cpp polls while it computes a batch. When it returns
    /// `true`, [`decode`](Self::decode) returns [`DecodeError::Aborted`] (and
    /// [`encode`](Self::encode) [`EncodeError::Aborted`]).
    ///
    /// The ubatches processed before the abort stay in the context's memory: query the
    /// sequence positions before continuing. A panic in `callback` counts as an abort request.
    ///
    /// llama.cpp hands the callback to the backends that support it. In the vendored release
    /// these are the CPU and Metal backends; on other backends (CUDA, Vulkan, ...) the request
    /// is only seen between graph computations, if at all, so poll your own flag between
    /// batches as well.
    ///
    /// The callback may be called from a backend worker thread, hence `Send`. It replaces any
    /// earlier callback.
    pub fn set_abort_callback(&mut self, callback: impl FnMut() -> bool + Send + 'static) {
        let boxed: Box<Mutex<Box<AbortFn>>> = Box::new(Mutex::new(Box::new(callback)));
        let data = std::ptr::from_ref::<Mutex<Box<AbortFn>>>(&boxed)
            .cast::<c_void>()
            .cast_mut();
        // SAFETY: `data` points into a heap allocation that `self` keeps until the callback
        // is replaced or cleared (after llama.cpp got the new pointer) or the context is freed.
        unsafe {
            llama_cpp_sys_2::llama_set_abort_callback(
                self.context.as_mut_ptr(),
                Some(context_abort_trampoline),
                data,
            );
        }
        self.abort_callback = Some(boxed);
    }

    /// Removes the callback set with [`Self::set_abort_callback`].
    pub fn clear_abort_callback(&mut self) {
        unsafe {
            llama_cpp_sys_2::llama_set_abort_callback(
                self.context.as_mut_ptr(),
                None,
                std::ptr::null_mut(),
            );
        }
        self.abort_callback = None;
    }

    /// Whether a callback set with [`Self::set_abort_callback`] is registered.
    #[must_use]
    pub fn has_abort_callback(&self) -> bool {
        self.abort_callback.is_some()
    }

    /// Returns the context's reusable native batch, creating it on first use.
    fn native_batch(&mut self) -> Option<NonNull<llama_cpp_sys_2::llama_batch_ext>> {
        if self.batch_ext.is_none() {
            let raw = unsafe { llama_cpp_sys_2::llama_batch_ext_init(self.context.as_mut_ptr()) };
            self.batch_ext = NonNull::new(raw);
            #[cfg(test)]
            if self.batch_ext.is_some() {
                self.batch_ext_creations += 1;
            }
        }
        self.batch_ext
    }

    /// Copies `batch` into the context's native batch and processes it.
    ///
    /// The batch is never modified. Every rejection that is detected before `llama_process`
    /// leaves the context's memory untouched.
    fn submit(&mut self, batch: &LlamaBatch<'_>, kind: ProcessKind) -> Result<(), SubmitFailure> {
        use llama_cpp_sys_2 as sys;

        let n_tokens = batch.tokens().len();
        let n_batch = self.n_batch();
        if n_tokens > usize::try_from(n_batch).unwrap_or(usize::MAX) {
            return Err(SubmitFailure::Invalid(InvalidBatchReason::TooManyTokens {
                n_tokens,
                n_batch,
            }));
        }

        // Resolved on every submit, and never stored: continues from the current end of
        // sequence 0, or 0 when the context has no memory.
        let next_pos = if batch.has_implicit_pos() {
            let mem = unsafe { sys::llama_get_memory(self.context.as_ptr()) };
            if mem.is_null() {
                0
            } else {
                unsafe { sys::llama_memory_seq_pos_max(mem, 0) }.saturating_add(1)
            }
        } else {
            0
        };

        // Allocation of the native batch failed. There is no code for this upstream, so
        // report it as an unknown error.
        let Some(ext) = self.native_batch() else {
            return Err(SubmitFailure::Code(NonZeroI32::MIN));
        };
        let ext = ext.as_ptr();
        unsafe { sys::llama_batch_ext_clear(ext) };

        let entries = batch
            .tokens()
            .iter()
            .zip(batch.seq_ids_per_token())
            .zip(batch.outputs())
            .enumerate();
        for (index, ((&token, seq_ids), &output)) in entries {
            let Some((&first, rest)) = seq_ids.split_first() else {
                return Err(SubmitFailure::Invalid(InvalidBatchReason::NoSequence {
                    index,
                }));
            };

            let idx = unsafe { sys::llama_batch_ext_add_token(ext, first, token) };
            if idx < 0 {
                let reason = match idx {
                    -2 => InvalidBatchReason::InvalidToken { index },
                    -3 => InvalidBatchReason::InvalidSeqId {
                        index,
                        seq_id: first,
                    },
                    _ => InvalidBatchReason::Rejected { index },
                };
                return Err(SubmitFailure::Invalid(reason));
            }

            for &seq_id in rest {
                if !unsafe { sys::llama_batch_ext_add_seq(ext, idx, seq_id) } {
                    return Err(SubmitFailure::Invalid(InvalidBatchReason::InvalidSeqId {
                        index,
                        seq_id,
                    }));
                }
            }

            let pos = if batch.has_implicit_pos() {
                next_pos.saturating_add(i32::try_from(index).unwrap_or(i32::MAX))
            } else {
                batch.positions()[index]
            };
            // Token entries only read the first position.
            let positions: [sys::llama_pos; 4] = [pos, 0, 0, 0];
            if !unsafe { sys::llama_batch_ext_set_pos(ext, idx, positions.as_ptr()) }
                || !unsafe { sys::llama_batch_ext_set_output_logits(ext, idx, output) }
            {
                return Err(SubmitFailure::Invalid(InvalidBatchReason::Rejected {
                    index,
                }));
            }
        }

        let process_type = match kind {
            ProcessKind::Decode => sys::LLAMA_PROCESS_TYPE_DECODE,
            ProcessKind::Encode => sys::LLAMA_PROCESS_TYPE_ENCODE,
        };
        let result = unsafe { sys::llama_process(self.context.as_mut_ptr(), process_type, ext) };
        match NonZeroI32::new(result) {
            None => Ok(()),
            Some(code) => Err(SubmitFailure::Code(code)),
        }
    }

    /// Decodes the batch.
    ///
    /// The batch is copied into a native batch owned by the context and is **not modified**,
    /// whether the call succeeds or fails. For batches made with
    /// [`LlamaBatch::get_one`], positions are resolved from the context's memory (the end of
    /// sequence 0) on every call, so decoding the same `get_one` batch twice places its tokens
    /// at consecutive positions.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::InvalidBatch`] if the batch is rejected before submission (too many
    ///   tokens for `n_batch`, a token outside the vocabulary, an invalid sequence id, or a token
    ///   without a sequence). The context's memory is unchanged in that case.
    /// - Other `DecodeError`s if the decoding failed.
    pub fn decode(&mut self, batch: &mut LlamaBatch) -> Result<(), DecodeError> {
        self.submit(batch, ProcessKind::Decode)
            .map_err(DecodeError::from)
    }

    /// Encodes the batch.
    ///
    /// Like [`decode`](Self::decode), the batch is **not modified**, and `get_one` positions
    /// follow the context's current memory (or start at 0 when the context has none).
    ///
    /// # Errors
    ///
    /// - [`EncodeError::InvalidBatch`] if the batch is rejected before submission, see
    ///   [`decode`](Self::decode).
    /// - Other `EncodeError`s if the encoding failed.
    pub fn encode(&mut self, batch: &mut LlamaBatch) -> Result<(), EncodeError> {
        self.submit(batch, ProcessKind::Encode)
            .map_err(EncodeError::from)
    }

    /// Get a mutable pointer to `llama_context` for the cases where the
    /// mutation only happens via `llama_synchronize`.
    ///
    /// # Safety
    ///
    /// Whatever this is passed to must only mutate the state that
    /// `llama_synchronize` mutates, all other state (such as logits etc.)
    /// must remain as-is.
    ///
    /// This is important for allowing logit and embedding methods to return
    /// `&` references, which would otherwise be unsound if these could be
    /// invalidated by a later method call on `LlamaContext`.
    pub(crate) unsafe fn synchronizable_ptr(&self) -> *mut llama_cpp_sys_2::llama_context {
        // SAFETY: LlamaContext effectively contains `Cell`s in various
        // places, which are updated when `llama_synchronize` is called.
        unsafe { self.context.as_mut_ptr_unsound() }
    }

    /// Explicitly wait until all computations are finished.
    ///
    /// This is automatically done when using methods such as
    /// [`get_logits_ith`][Self::get_logits_ith] to obtain computation results
    /// and is not necessary to call it explicitly in most cases.
    pub fn synchronize(&self) {
        unsafe { llama_cpp_sys_2::llama_synchronize(self.synchronizable_ptr()) }
    }

    /// Get the embeddings for the `i`th sequence in the current context.
    ///
    /// Returns a slice containing the embeddings for the last decoded batch.
    /// The size is the pooling-derived output width: `n_cls_out` for RANK,
    /// `n_embd_out` otherwise — NOT `n_embd` (llama.h:1029 /
    /// llama-context.cpp's extraction switch).
    ///
    /// # Errors
    ///
    /// - When the current context was constructed without enabling embeddings.
    /// - If the current model had a pooling type of [`llama_cpp_sys_2::LLAMA_POOLING_TYPE_NONE`]
    /// - If the given sequence index exceeds the max sequence id.
    ///
    /// # Panics
    ///
    /// * `n_embd` does not fit into a usize
    pub fn embeddings_seq_ith(&self, i: i32) -> Result<&[f32], EmbeddingsSeqError> {
        unsafe {
            let embeddings =
                llama_cpp_sys_2::llama_get_embeddings_seq(self.synchronizable_ptr(), i);

            if embeddings.is_null() {
                Err(EmbeddingsSeqError(()))
            } else {
                Ok(slice::from_raw_parts(embeddings, self.embeddings_out_len()))
            }
        }
    }

    /// Get the embeddings for the `i`th token in the current context.
    ///
    /// # Returns
    ///
    /// A slice containing the embeddings for the last decoded batch of the given token.
    /// The size is the pooling-derived output width: `n_cls_out` for RANK,
    /// `n_embd_out` otherwise — NOT `n_embd` (llama.h:1029 /
    /// llama-context.cpp's extraction switch).
    ///
    /// # Errors
    ///
    /// - When the current context was constructed without enabling embeddings.
    /// - When the given token didn't have logits enabled when it was passed.
    /// - If the given token index exceeds the max token id.
    ///
    /// # Panics
    ///
    /// * `n_embd` does not fit into a usize
    pub fn embeddings_ith(&self, i: i32) -> Result<&[f32], EmbeddingsError> {
        unsafe {
            let embedding = llama_cpp_sys_2::llama_get_embeddings_ith(self.synchronizable_ptr(), i);
            // Technically also possible whenever `i >= batch.n_tokens`, but no good way of checking `n_tokens` here.
            if embedding.is_null() {
                Err(EmbeddingsError(()))
            } else {
                Ok(slice::from_raw_parts(embedding, self.embeddings_out_len()))
            }
        }
    }

    /// The correct output width for an embeddings read, keyed on the context's
    /// LIVE pooling type rather than the model's `n_embd`.
    ///
    /// RANK reads return `float[n_cls_out]` (default 1) per llama.h:1029; every
    /// other pooling mode extracts at `n_embd_out` per llama-context.cpp's
    /// extraction switch (which diverges from `n_embd` whenever
    /// `{arch}.embedding_length_out` is present).
    fn embeddings_out_len(&self) -> usize {
        let pooling = unsafe { llama_cpp_sys_2::llama_pooling_type(self.context.as_ptr()) };

        let model = self.model_ptr();
        if pooling == llama_cpp_sys_2::LLAMA_POOLING_TYPE_RANK {
            let n_cls_out = unsafe { llama_cpp_sys_2::llama_model_n_cls_out(model) };
            usize::try_from(n_cls_out).expect("n_cls_out does not fit into a usize")
        } else {
            let n_embd_out = unsafe { llama_cpp_sys_2::llama_model_n_embd_out(model) };
            usize::try_from(n_embd_out).expect("n_embd_out does not fit into a usize")
        }
    }

    /// Get the logits for the last token in the context.
    ///
    /// # Returns
    /// An iterator over unsorted `LlamaTokenData` containing the
    /// logits for the last token in the context.
    ///
    /// # Panics
    ///
    /// - underlying logits data is null
    pub fn candidates(&self) -> impl Iterator<Item = LlamaTokenData> + '_ {
        (0_i32..).zip(self.get_logits()).map(|(i, logit)| {
            let token = LlamaToken::new(i);
            LlamaTokenData::new(token, *logit, 0_f32)
        })
    }

    /// Get the token data array for the last token in the context.
    ///
    /// This is a convience method that implements:
    /// ```ignore
    /// LlamaTokenDataArray::from_iter(ctx.candidates(), false)
    /// ```
    ///
    /// # Panics
    ///
    /// - underlying logits data is null
    #[must_use]
    pub fn token_data_array(&self) -> LlamaTokenDataArray {
        LlamaTokenDataArray::from_iter(self.candidates(), false)
    }

    /// Token logits obtained from the last call to `decode()`.
    /// The logits for which `batch.logits[i] != 0` are stored contiguously
    /// in the order they have appeared in the batch.
    /// Rows: number of tokens for which `batch.logits[i] != 0`
    /// Cols: `n_vocab`
    ///
    /// # Returns
    ///
    /// A slice containing the logits for the last decoded token.
    /// The size corresponds to the `n_vocab` parameter of the context's model.
    ///
    /// # Panics
    ///
    /// - `n_vocab` does not fit into a usize
    /// - token data returned is null
    #[must_use]
    pub fn get_logits(&self) -> &[f32] {
        let data = unsafe { llama_cpp_sys_2::llama_get_logits(self.synchronizable_ptr()) };
        assert!(!data.is_null(), "logits data for last token is null");

        let model = self.model_ptr();
        let vocab = unsafe { llama_cpp_sys_2::llama_model_get_vocab(model) };
        let n_vocab = unsafe { llama_cpp_sys_2::llama_vocab_n_tokens(vocab) };
        let len = usize::try_from(n_vocab).expect("n_vocab does not fit into a usize");

        unsafe { slice::from_raw_parts(data, len) }
    }

    /// Get the logits for the ith token in the context.
    ///
    /// # Panics
    ///
    /// - logit `i` is not initialized.
    pub fn candidates_ith(&self, i: i32) -> impl Iterator<Item = LlamaTokenData> + '_ {
        (0_i32..).zip(self.get_logits_ith(i)).map(|(i, logit)| {
            let token = LlamaToken::new(i);
            LlamaTokenData::new(token, *logit, 0_f32)
        })
    }

    /// Get the token data array for the ith token in the context.
    ///
    /// This is a convience method that implements:
    /// ```ignore
    /// LlamaTokenDataArray::from_iter(ctx.candidates_ith(i), false)
    /// ```
    ///
    /// # Panics
    ///
    /// - logit `i` is not initialized.
    #[must_use]
    pub fn token_data_array_ith(&self, i: i32) -> LlamaTokenDataArray {
        LlamaTokenDataArray::from_iter(self.candidates_ith(i), false)
    }

    /// Get the logits for the ith token in the context.
    ///
    /// # Panics
    ///
    /// - `i` is greater than `n_ctx`
    /// - `n_vocab` does not fit into a usize
    /// - logit `i` is not initialized.
    #[must_use]
    pub fn get_logits_ith(&self, i: i32) -> &[f32] {
        let data = unsafe { llama_cpp_sys_2::llama_get_logits_ith(self.synchronizable_ptr(), i) };

        if data.is_null() {
            panic!("invalid logit index {i}");
        }

        let model = self.model_ptr();
        let vocab = unsafe { llama_cpp_sys_2::llama_model_get_vocab(model) };
        let n_vocab = unsafe { llama_cpp_sys_2::llama_vocab_n_tokens(vocab) };
        let len = usize::try_from(n_vocab).expect("n_vocab does not fit into a usize");

        unsafe { slice::from_raw_parts(data, len) }
    }

    /// Reset the timings for the context.
    pub fn reset_timings(&mut self) {
        unsafe { llama_cpp_sys_2::llama_perf_context_reset(self.context.as_mut_ptr()) }
    }

    /// Returns the timings for the context.
    pub fn timings(&mut self) -> LlamaTimings {
        let timings = unsafe { llama_cpp_sys_2::llama_perf_context(self.context.as_ptr()) };
        LlamaTimings { timings }
    }

    /// Sets a lora adapter.
    ///
    /// # Errors
    ///
    /// See [`LlamaLoraAdapterSetError`] for more information.
    pub fn lora_adapter_set(
        &mut self,
        adapter: &mut LlamaLoraAdapter,
        scale: f32,
    ) -> Result<(), LlamaLoraAdapterSetError> {
        let mut adapters = [adapter.lora_adapter.as_mut_ptr()];
        let mut scales = [scale];
        let err_code = unsafe {
            llama_cpp_sys_2::llama_set_adapters_lora(
                self.context.as_mut_ptr(),
                adapters.as_mut_ptr(),
                1,
                scales.as_mut_ptr(),
            )
        };
        if err_code != 0 {
            return Err(LlamaLoraAdapterSetError::ErrorResult(err_code));
        }

        tracing::debug!("Set lora adapter");
        Ok(())
    }

    /// Remove all lora adapters.
    ///
    /// Note: The upstream API now replaces all adapters at once via
    /// `llama_set_adapters_lora`. This clears all adapters from the context.
    ///
    /// # Errors
    ///
    /// See [`LlamaLoraAdapterRemoveError`] for more information.
    pub fn lora_adapter_remove(
        &mut self,
        _adapter: &mut LlamaLoraAdapter,
    ) -> Result<(), LlamaLoraAdapterRemoveError> {
        let err_code = unsafe {
            llama_cpp_sys_2::llama_set_adapters_lora(
                self.context.as_mut_ptr(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        };
        if err_code != 0 {
            return Err(LlamaLoraAdapterRemoveError::ErrorResult(err_code));
        }

        tracing::debug!("Remove lora adapter");
        Ok(())
    }

    /// Get the backend-sampled token at the given index.
    ///
    /// This is part of the experimental backend sampling API. Only usable
    /// when the context was created with at least one `llama_sampler_seq_config`.
    ///
    /// Returns `None` if no token was sampled at the given index
    /// (i.e. the C API returned `LLAMA_TOKEN_NULL`).
    ///
    /// # Arguments
    ///
    /// * `i` - The token index, matching the order from the batch.
    #[must_use]
    pub fn sampled_token_ith(&self, i: i32) -> Option<LlamaToken> {
        let token =
            unsafe { llama_cpp_sys_2::llama_get_sampled_token_ith(self.synchronizable_ptr(), i) };
        // LLAMA_TOKEN_NULL is #define'd as -1 in llama.h (not exposed by bindgen)
        if token == -1 {
            None
        } else {
            Some(LlamaToken(token))
        }
    }

    /// Print a breakdown of per-device memory use to the default logger.
    #[cfg(feature = "common")]
    pub fn print_memory_breakdown(&self) {
        unsafe { llama_cpp_sys_2::llama_rs_memory_breakdown_print(self.context.as_ptr()) }
    }

    /// Probe what this context can do when the end of a sequence is removed
    /// (llama.cpp's `common_context_can_seq_rm`).
    ///
    /// The probe decodes two tokens and then clears the memory, so call it on a fresh
    /// context, before it holds anything worth keeping.
    #[cfg(feature = "common")]
    pub fn can_seq_rm(&mut self) -> SeqRmSupport {
        let raw =
            unsafe { llama_cpp_sys_2::llama_rs_context_can_seq_rm(self.context.as_mut_ptr()) };
        SeqRmSupport::from_raw(raw)
    }
}

/// What a context can do when part of a sequence is removed.
///
/// Mirrors llama.cpp's `common_context_seq_rm_type`.
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqRmSupport {
    /// Removal is not supported (no memory module, or the probe failed).
    None,
    /// Any range at the end of a sequence can be removed.
    Partial,
    /// Only whole sequences can be removed (recurrent and hybrid models, sliding-window
    /// models without `swa_full`).
    WholeSequencesOnly,
    /// Partial removal is possible, bounded by the model's recurrent-state history.
    Bounded,
}

#[cfg(feature = "common")]
impl SeqRmSupport {
    fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Partial,
            2 => Self::WholeSequencesOnly,
            3 => Self::Bounded,
            _ => Self::None,
        }
    }
}

impl Drop for LlamaContext<'_> {
    fn drop(&mut self) {
        // The native batch refers to the context's memory, so it must go first.
        if let Some(batch) = self.batch_ext.take() {
            unsafe { llama_cpp_sys_2::llama_batch_ext_free(batch.as_ptr()) }
        }
        unsafe { llama_cpp_sys_2::llama_free(self.context.as_mut_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static_assertions::assert_impl_all!(LlamaContext<'static>: Send);
    // This would be unsound, see `impl Send for LlamaContext`.
    static_assertions::assert_not_impl_any!(LlamaContext<'static>: Sync);

    use crate::context::params::LlamaContextParams;
    use crate::model::LlamaModel;
    use crate::test_env;
    use std::num::NonZeroU32;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn params(n_seq_max: u32, n_batch: u32) -> LlamaContextParams {
        LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(512))
            .with_n_seq_max(n_seq_max)
            // A token that belongs to several sequences needs a unified KV cache.
            .with_kv_unified(true)
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch.min(512))
    }

    fn ctx_with<'m>(model: &'m LlamaModel, n_seq_max: u32, n_batch: u32) -> LlamaContext<'m> {
        model
            .new_context(test_env::backend(), params(n_seq_max, n_batch))
            .expect("context")
    }

    fn model() -> LlamaModel {
        test_env::load_model(&test_env::model_path())
    }

    fn toks(model: &LlamaModel, n: usize) -> Vec<LlamaToken> {
        let all = model.vocab().tokenize(
            b"The quick brown fox jumps over the lazy dog again and again",
            true,
            false,
        );
        assert!(all.len() >= n, "test prompt too short");
        all[..n].to_vec()
    }

    /// Everything observable about a batch, for before / after comparisons.
    fn snapshot(batch: &LlamaBatch<'_>) -> (Vec<i32>, Vec<i32>, Vec<Vec<i32>>, Vec<bool>, i32) {
        (
            batch.tokens().to_vec(),
            batch.positions().to_vec(),
            batch.seq_ids_per_token().map(<[i32]>::to_vec).collect(),
            batch.outputs().to_vec(),
            batch.n_tokens(),
        )
    }

    /// Prints what the probe reports for `LLAMA_TEST_MODEL`. For a `qwen35` (hybrid)
    /// model the expected answer is `WholeSequencesOnly`.
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn can_seq_rm_reports_the_model_memory_kind() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let support = ctx.can_seq_rm();
        println!(
            "can_seq_rm = {support:?}, is_hybrid = {}, is_recurrent = {}, n_swa = {}",
            model.is_hybrid(),
            model.is_recurrent(),
            model.n_swa()
        );
        if model.is_hybrid() || model.is_recurrent() {
            assert_eq!(support, SeqRmSupport::WholeSequencesOnly);
        }
        // The probe clears the memory.
        assert_eq!(ctx.kv_cache_seq_pos_max(0), -1);
    }

    /// "Multi-sequence token decoded"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn multi_sequence_token_decoded() {
        let model = model();
        let mut ctx = ctx_with(&model, 2, 64);
        let t = toks(&model, 1);
        let mut batch = LlamaBatch::new(4, 2);
        batch.add(t[0], 0, &[0, 1], true).unwrap();
        ctx.decode(&mut batch).unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 0);
        assert_eq!(ctx.kv_cache_seq_pos_max(1), 0);
    }

    /// "More sequence ids than n_seq_max" (the decode half)
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn more_sequence_ids_than_n_seq_max_decode() {
        let model = model();
        let t = toks(&model, 1);

        // Created with n_seq_max = 1 but carrying three ids: `add` accepts, decode rejects.
        let mut ctx = ctx_with(&model, 1, 64);
        let mut batch = LlamaBatch::new(4, 1);
        batch.add(t[0], 0, &[0, 1, 2], true).unwrap();
        assert_eq!(
            ctx.decode(&mut batch),
            Err(DecodeError::InvalidBatch(
                InvalidBatchReason::InvalidSeqId {
                    index: 0,
                    seq_id: 1
                }
            ))
        );

        // A context that accepts three sequences gets all three ids submitted.
        let mut ctx = ctx_with(&model, 3, 64);
        ctx.decode(&mut batch).unwrap();
        for seq in 0..3 {
            assert_eq!(ctx.kv_cache_seq_pos_max(seq), 0, "sequence {seq}");
        }
    }

    /// "Output flag controls logits availability"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn output_flag_controls_logits() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 3);
        let mut batch = LlamaBatch::new(4, 1);
        batch.add_sequence(&t, 0, false).unwrap();
        ctx.decode(&mut batch).unwrap();
        let n_vocab = usize::try_from(model.n_vocab()).unwrap();
        assert_eq!(ctx.get_logits_ith(2).len(), n_vocab);
        for i in 0..2 {
            let err = catch_unwind(AssertUnwindSafe(|| ctx.get_logits_ith(i).len()))
                .expect_err("logits without output flag must panic");
            let msg = err
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            assert!(msg.contains("invalid logit index"), "{msg}");
        }
    }

    /// "Batch unchanged by decode", on success and on failure
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn batch_unchanged_by_decode() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 3);

        let mut batch = LlamaBatch::new(8, 1);
        batch.add_sequence(&t, 0, false).unwrap();
        let before = snapshot(&batch);
        ctx.decode(&mut batch).unwrap();
        assert_eq!(snapshot(&batch), before);

        let one = [t[0]];
        let mut implicit = LlamaBatch::get_one(&one).unwrap();
        let before = snapshot(&implicit);
        ctx.decode(&mut implicit).unwrap();
        assert_eq!(snapshot(&implicit), before);

        let mut bad = LlamaBatch::new(8, 1);
        bad.add(t[0], 0, &[], true).unwrap();
        let before = snapshot(&bad);
        assert!(ctx.decode(&mut bad).is_err());
        assert_eq!(snapshot(&bad), before);
    }

    /// "Consecutive get_one decodes"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn consecutive_get_one_decodes() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 4);
        let n_vocab = usize::try_from(model.n_vocab()).unwrap();

        let first = &t[..3];
        ctx.decode(&mut LlamaBatch::get_one(first).unwrap())
            .unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 2);
        assert_eq!(ctx.get_logits_ith(2).len(), n_vocab);

        let second = &t[3..];
        ctx.decode(&mut LlamaBatch::get_one(second).unwrap())
            .unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 3);
        assert_eq!(ctx.kv_cache_seq_pos_min(0), 0);
        assert_eq!(ctx.get_logits_ith(0).len(), n_vocab);
    }

    /// "Same get_one batch decoded twice"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn same_get_one_batch_decoded_twice() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 1);
        let mut batch = LlamaBatch::get_one(&t).unwrap();
        ctx.decode(&mut batch).unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 0);
        ctx.decode(&mut batch).unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 1);
        assert_eq!(ctx.kv_cache_seq_pos_min(0), 0);
    }

    /// "Resubmitting after a KV-cache edit"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn resubmitting_after_kv_cache_edit() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 2);
        let mut batch = LlamaBatch::get_one(&t).unwrap();
        ctx.decode(&mut batch).unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 1);
        ctx.kv_cache_seq_rm(0, Some(1), None).unwrap();
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 0);
        ctx.decode(&mut batch).unwrap();
        // `a` and `b` now sit at positions 1 and 2.
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 2);
    }

    /// "Empty batch"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn empty_batch() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let mut batch = LlamaBatch::new(4, 1);
        assert_eq!(ctx.decode(&mut batch), Err(DecodeError::NTokensZero));
    }

    /// "Batch larger than context batch size"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn batch_larger_than_context_batch_size() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 8);
        assert_eq!(ctx.n_batch(), 8);
        let t = toks(&model, 1);
        let mut batch = LlamaBatch::new(16, 1);
        for i in 0..9 {
            batch.add(t[0], i, &[0], false).unwrap();
        }
        assert_eq!(
            ctx.decode(&mut batch),
            Err(DecodeError::InvalidBatch(
                InvalidBatchReason::TooManyTokens {
                    n_tokens: 9,
                    n_batch: 8
                }
            ))
        );
        assert_eq!(ctx.kv_cache_seq_pos_max(0), -1);
    }

    /// "Sequence id out of range"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn sequence_id_out_of_range() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 3);
        let mut batch = LlamaBatch::new(4, 1);
        batch.add(t[0], 0, &[0], false).unwrap();
        batch.add(t[1], 1, &[0], false).unwrap();
        batch.add(t[2], 2, &[5], true).unwrap();
        assert_eq!(
            ctx.decode(&mut batch),
            Err(DecodeError::InvalidBatch(
                InvalidBatchReason::InvalidSeqId {
                    index: 2,
                    seq_id: 5
                }
            ))
        );
        assert_eq!(ctx.kv_cache_seq_pos_max(0), -1);
    }

    /// "Token id out of vocabulary"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn token_id_out_of_vocabulary() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let mut batch = LlamaBatch::new(4, 1);
        batch
            .add(LlamaToken::new(model.n_vocab()), 0, &[0], true)
            .unwrap();
        assert_eq!(
            ctx.decode(&mut batch),
            Err(DecodeError::InvalidBatch(
                InvalidBatchReason::InvalidToken { index: 0 }
            ))
        );
        assert_eq!(ctx.kv_cache_seq_pos_max(0), -1);
    }

    /// "Token without a sequence"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn token_without_a_sequence() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 1);
        let mut batch = LlamaBatch::new(4, 1);
        batch.add(t[0], 0, &[], true).unwrap();
        assert_eq!(
            ctx.decode(&mut batch),
            Err(DecodeError::InvalidBatch(InvalidBatchReason::NoSequence {
                index: 0
            }))
        );
        assert_eq!(ctx.kv_cache_seq_pos_max(0), -1);
    }

    /// "Long generation loop": one native batch for the whole life of the context.
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn long_generation_loop() {
        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 1);
        let mut batch = LlamaBatch::new(1, 1);
        for i in 0..10_000 {
            batch.clear();
            batch.add(t[0], i % 128, &[0], true).unwrap();
            ctx.decode(&mut batch).unwrap();
            if i % 128 == 127 {
                ctx.clear_kv_cache();
            }
        }
        assert_eq!(ctx.batch_ext_creations, 1);
        // The native batch is freed before the context (see `Drop`).
        drop(ctx);
    }

    /// "Context without memory" and "Embedding model encode"
    #[test]
    #[ignore = "needs LLAMA_TEST_EMBED_MODEL"]
    fn embedding_model_encode() {
        let model = test_env::load_model(&test_env::embed_model_path());
        let mut ctx = model
            .new_context(test_env::backend(), params(2, 64).with_embeddings(true))
            .expect("embedding context");
        let n_embd = usize::try_from(model.n_embd()).unwrap();

        // two sequences, both with output
        let a = model.vocab().tokenize(b"hello world", true, false);
        let b = model.vocab().tokenize(b"good morning", true, false);
        let mut batch = LlamaBatch::new(64, 2);
        batch.add_sequence(&a, 0, false).unwrap();
        batch.add_sequence(&b, 1, false).unwrap();
        ctx.encode(&mut batch).expect("encode");
        assert_eq!(ctx.embeddings_seq_ith(0).unwrap().len(), n_embd);
        assert_eq!(ctx.embeddings_seq_ith(1).unwrap().len(), n_embd);

        // a get_one batch on a context without memory starts at position 0
        let mut one = LlamaBatch::get_one(&a).unwrap();
        ctx.encode(&mut one).expect("encode get_one");
        assert_eq!(ctx.embeddings_seq_ith(0).unwrap().len(), n_embd);
    }

    /// The trampoline forwards the closure's answer and turns a panic into an abort request.
    #[test]
    fn abort_trampoline_forwards_and_catches_panics() {
        let yes: Mutex<Box<AbortFn>> = Mutex::new(Box::new(|| true));
        let no: Mutex<Box<AbortFn>> = Mutex::new(Box::new(|| false));
        let boom: Mutex<Box<AbortFn>> = Mutex::new(Box::new(|| panic!("callback panics")));
        let call = |m: &Mutex<Box<AbortFn>>| unsafe {
            context_abort_trampoline(std::ptr::from_ref(m).cast::<c_void>().cast_mut())
        };
        assert!(call(&yes));
        assert!(!call(&no));
        assert!(call(&boom));
        // The panic poisoned the lock: later polls keep asking to abort.
        assert!(call(&boom));
    }

    /// The getters report what the context was created with.
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn sequence_getters_match_parameters() {
        let model = model();
        let ctx = ctx_with(&model, 2, 64);
        assert_eq!(ctx.n_seq_max(), 2);
        // Unified cache: one sequence can use the whole context.
        assert_eq!(ctx.n_ctx_seq(), ctx.n_ctx());
        assert_eq!(ctx.n_rs_seq(), params(2, 64).n_rs_seq());

        let split = model
            .new_context(test_env::backend(), params(2, 64).with_kv_unified(false))
            .expect("context");
        assert!(split.n_ctx_seq() <= split.n_ctx());
    }

    /// A callback that asks to stop makes `decode` return `Aborted`; clearing it lets the
    /// next decode run. Only meaningful on a backend that polls the callback (CPU, Metal).
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn abort_callback_stops_decode() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let model = model();
        let mut ctx = ctx_with(&model, 1, 64);
        let t = toks(&model, 4);
        let polls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&polls);
        ctx.set_abort_callback(move || {
            seen.fetch_add(1, Ordering::Relaxed);
            true
        });
        assert!(ctx.has_abort_callback());

        let mut batch = LlamaBatch::new(8, 1);
        batch.add_sequence(&t, 0, false).unwrap();
        let result = ctx.decode(&mut batch);
        if polls.load(Ordering::Relaxed) > 0 {
            assert_eq!(result, Err(DecodeError::Aborted));
        } else {
            println!("the backend did not poll the abort callback: {result:?}");
        }

        ctx.clear_abort_callback();
        assert!(!ctx.has_abort_callback());
        ctx.clear_kv_cache();
        ctx.decode(&mut batch)
            .expect("decode after clearing the callback");
        assert_eq!(ctx.kv_cache_seq_pos_max(0), 3);
    }
}
