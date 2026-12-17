//! Experimental wrappers for llama.cpp speculative decoding helpers.

use crate::context::linked::LinkedContexts;
use crate::context::LlamaContext;
use crate::llama_batch::LlamaBatch;
use crate::ptr::Ptr;
use crate::status_is_ok;
use crate::token::LlamaToken;

/// Parameters for same-model MTP speculative decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpSpeculativeParams {
    /// Maximum number of draft tokens to propose.
    pub n_max: i32,
    /// Minimum number of draft tokens required before returning a draft.
    pub n_min: i32,
    /// Minimum draft probability accepted by llama.cpp's MTP drafter.
    pub p_min: f32,
}

impl Default for MtpSpeculativeParams {
    fn default() -> Self {
        Self {
            n_max: 3,
            n_min: 0,
            p_min: 0.0,
        }
    }
}

/// Errors returned by the MTP speculative wrapper.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum MtpSpeculativeError {
    /// Invalid parameters were provided.
    #[error("invalid MTP speculative parameters")]
    InvalidParams,
    /// llama.cpp returned a null speculative handle.
    #[error("llama.cpp failed to initialize MTP speculative decoding")]
    InitFailed,
    /// llama.cpp rejected a wrapper call.
    #[error("llama.cpp MTP speculative call failed with status {0}")]
    Status(i32),
    /// The draft output exceeded the caller-provided bound.
    #[error("llama.cpp MTP draft exceeded configured maximum")]
    DraftOverflow,
}

/// RAII owner for a same-model MTP speculative context.
///
/// This wrapper currently binds llama.cpp's speculative state to sequence 0.
/// Batches passed to [`Self::process`] must therefore contain only sequence 0.
///
/// Drop order: `raw` is freed first by the `Drop` impl, then fields drop in declaration
/// order, so `draft_context` drops before `target_context`. This ordering is required for
/// linked contexts (v1.2.0+) where the draft references its target; dropping the target
/// first would trip upstream's parent-outlives-children check.
#[derive(Debug)]
pub struct MtpSpeculative<'model> {
    raw: Ptr<llama_cpp_sys_2::llama_rs_mtp_speculative>,
    draft_context: LlamaContext<'model>,
    target_context: LlamaContext<'model>,
    n_max: usize,
}

// SAFETY: Similar to `LlamaContext`; not bound to any particular thread, but
// also cannot be used from multiple threads at a time.
unsafe impl Send for MtpSpeculative<'_> {}

impl<'model> MtpSpeculative<'model> {
    /// Create a new MTP speculative helper from a target context and an MTP
    /// draft context.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters are invalid or llama.cpp cannot
    /// initialize the speculative implementation for the loaded model.
    pub fn new(
        mut target_context: LlamaContext<'model>,
        mut draft_context: LlamaContext<'model>,
        params: MtpSpeculativeParams,
    ) -> Result<Self, MtpSpeculativeError> {
        let n_max = validate_params(params)?;

        let raw = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_init(
                target_context.context.as_mut_ptr(),
                draft_context.context.as_mut_ptr(),
                params.n_max,
                params.n_min,
                params.p_min,
            )
        };
        let raw = Ptr::new(raw).ok_or(MtpSpeculativeError::InitFailed)?;

        Ok(Self {
            raw,
            draft_context,
            target_context,
            n_max,
        })
    }

    /// Create an MTP speculative helper from linked contexts.
    ///
    /// The contexts must already be linked via `ctx_other` (see
    /// [`LinkedContexts`]). This constructor takes ownership of both contexts and
    /// ensures the draft drops before the target, matching the linked-context
    /// contract.
    ///
    /// # Errors
    ///
    /// Returns [`MtpSpeculativeError::InvalidParams`] if `n_min > n_max` or `n_max <= 0`.
    /// On init failure the draft context is dropped explicitly before the target.
    pub fn from_linked(
        linked: LinkedContexts<'model>,
        params: MtpSpeculativeParams,
    ) -> Result<Self, MtpSpeculativeError> {
        let n_max = validate_params(params)?;

        let (mut draft_context, mut target_context) = linked.into_parts();
        let raw = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_init(
                target_context.context.as_mut_ptr(),
                draft_context.context.as_mut_ptr(),
                params.n_max,
                params.n_min,
                params.p_min,
            )
        };
        let raw = match Ptr::new(raw) {
            Some(p) => p,
            None => {
                // Init failed; drop draft explicitly before target.
                drop(draft_context);
                drop(target_context);
                return Err(MtpSpeculativeError::InitFailed);
            }
        };

        Ok(Self {
            raw,
            draft_context,
            target_context,
            n_max,
        })
    }

    /// Access the target context.
    #[must_use]
    pub fn target_context(&self) -> &LlamaContext<'model> {
        &self.target_context
    }

    /// Access the target context for decode and cache rollback operations.
    pub fn target_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.target_context
    }

    /// Access the draft context for cache rollback operations.
    pub fn draft_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.draft_context
    }

    /// Begin a new generation from the given prompt tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn begin(&mut self, prompt_tokens: &[LlamaToken]) -> Result<(), MtpSpeculativeError> {
        let prompt = tokens_to_raw(prompt_tokens);
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_begin(
                self.raw.as_mut_ptr(),
                prompt.as_ptr(),
                prompt.len(),
            )
        };
        status_to_result(status)
    }

    /// Process a batch that was just decoded by the target context.
    ///
    /// The batch must be non-empty, contain token input for sequence 0 only, and carry explicit
    /// positions. Batches made with [`LlamaBatch::get_one`] have implicit positions and are
    /// therefore rejected.
    ///
    /// # Errors
    ///
    /// Returns `Status(-1)` (invalid argument) for a batch that does not meet the rules above;
    /// the drafter is left unchanged. Otherwise returns an error if llama.cpp cannot update the
    /// MTP draft context.
    pub fn process(&mut self, batch: &LlamaBatch<'_>) -> Result<(), MtpSpeculativeError> {
        validate_batch(batch)?;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_process(
                self.raw.as_mut_ptr(),
                batch.tokens().as_ptr(),
                batch.positions().as_ptr(),
                batch.outputs().as_ptr(),
                batch.tokens().len(),
            )
        };
        status_to_result(status)
    }

    /// Generate draft tokens after `id_last`.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the draft operation or emits more
    /// draft tokens than requested.
    pub fn draft(
        &mut self,
        n_past: i32,
        id_last: LlamaToken,
        prompt_tokens: &[LlamaToken],
    ) -> Result<Vec<LlamaToken>, MtpSpeculativeError> {
        if n_past < 0 {
            return Err(MtpSpeculativeError::InvalidParams);
        }

        let prompt = tokens_to_raw(prompt_tokens);
        let mut raw_out = vec![0; self.n_max];
        let mut out_len = 0_usize;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_draft(
                self.raw.as_mut_ptr(),
                n_past,
                id_last.0,
                prompt.as_ptr(),
                prompt.len(),
                raw_out.as_mut_ptr(),
                raw_out.len(),
                &raw mut out_len,
            )
        };
        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_ALLOCATION_FAILED {
            return Err(MtpSpeculativeError::DraftOverflow);
        }
        status_to_result(status)?;
        raw_out.truncate(out_len);
        Ok(raw_out.into_iter().map(LlamaToken).collect())
    }

    /// Notify llama.cpp how many draft tokens the target context accepted.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn accept(&mut self, n_accepted: u16) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_accept(self.raw.as_mut_ptr(), n_accepted)
        };
        status_to_result(status)
    }

    /// Copy the speculative state of sequence 0 (`common_speculative_get_state`).
    ///
    /// Returns `None` when the implementation holds no state to save.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn state(&mut self) -> Result<Option<Vec<u8>>, MtpSpeculativeError> {
        let mut has_state = false;
        let mut data: *mut u8 = std::ptr::null_mut();
        let mut len = 0_usize;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_get_state(
                self.raw.as_mut_ptr(),
                &raw mut has_state,
                &raw mut data,
                &raw mut len,
            )
        };
        status_to_result(status)?;
        if !has_state {
            return Ok(None);
        }
        let bytes = if data.is_null() {
            Vec::new()
        } else {
            // SAFETY: the shim returned `len` readable bytes in a malloc'ed buffer.
            let copy = unsafe { std::slice::from_raw_parts(data, len) }.to_vec();
            unsafe { llama_cpp_sys_2::llama_rs_string_free(data.cast()) };
            copy
        };
        Ok(Some(bytes))
    }

    /// Restore the speculative state of sequence 0 (`common_speculative_set_state`).
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn set_state(&mut self, data: &[u8]) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_set_state(
                self.raw.as_mut_ptr(),
                data.as_ptr(),
                data.len(),
            )
        };
        status_to_result(status)
    }
}

impl Drop for MtpSpeculative<'_> {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::llama_rs_mtp_speculative_free(self.raw.as_mut_ptr()) }
    }
}

/// Checks that a batch can be handed to the MTP drafter: it is non-empty, has explicit
/// positions, and every token belongs to sequence 0 and nothing else.
fn validate_batch(batch: &LlamaBatch<'_>) -> Result<(), MtpSpeculativeError> {
    let invalid =
        MtpSpeculativeError::Status(llama_cpp_sys_2::LLAMA_RS_STATUS_INVALID_ARGUMENT as i32);
    if batch.tokens().is_empty() || batch.has_implicit_pos() {
        return Err(invalid);
    }
    if batch.seq_ids_per_token().any(|seq_ids| seq_ids != [0]) {
        return Err(invalid);
    }
    Ok(())
}

/// Checks the parameters and returns `n_max` as a `usize`.
fn validate_params(params: MtpSpeculativeParams) -> Result<usize, MtpSpeculativeError> {
    if params.n_max <= 0 || params.n_min < 0 || params.n_min > params.n_max {
        return Err(MtpSpeculativeError::InvalidParams);
    }
    usize::try_from(params.n_max).map_err(|_| MtpSpeculativeError::InvalidParams)
}

fn tokens_to_raw(tokens: &[LlamaToken]) -> Vec<llama_cpp_sys_2::llama_token> {
    tokens.iter().map(|token| token.0).collect()
}

fn status_to_result(status: llama_cpp_sys_2::llama_rs_status) -> Result<(), MtpSpeculativeError> {
    if status_is_ok(status) {
        Ok(())
    } else {
        Err(MtpSpeculativeError::Status(status as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static_assertions::assert_impl_all!(MtpSpeculative<'static>: Send);
    // This would be unsound, see `impl Send for MtpSpeculative`.
    static_assertions::assert_not_impl_any!(MtpSpeculative<'static>: Sync);

    fn invalid() -> MtpSpeculativeError {
        MtpSpeculativeError::Status(llama_cpp_sys_2::LLAMA_RS_STATUS_INVALID_ARGUMENT as i32)
    }

    /// "Invalid MTP parameters"
    #[test]
    fn invalid_params_rejected() {
        let bad = |n_max, n_min| MtpSpeculativeParams {
            n_max,
            n_min,
            p_min: 0.0,
        };
        assert_eq!(
            validate_params(bad(2, 5)),
            Err(MtpSpeculativeError::InvalidParams)
        );
        assert_eq!(
            validate_params(bad(0, 0)),
            Err(MtpSpeculativeError::InvalidParams)
        );
        assert_eq!(
            validate_params(bad(3, -1)),
            Err(MtpSpeculativeError::InvalidParams)
        );
        assert_eq!(validate_params(MtpSpeculativeParams::default()), Ok(3));
    }

    /// "MTP from linked contexts" and "Drop MTP helper"
    #[test]
    #[ignore = "needs LLAMA_TEST_MTP_MODEL"]
    fn mtp_from_linked_contexts() {
        use crate::context::linked::LinkedContexts;
        use crate::context::params::{LlamaContextParams, LlamaContextType};
        use crate::model::params::LlamaModelParams;
        use crate::model::LlamaModel;
        use crate::test_env;

        let model = LlamaModel::load_from_file(
            test_env::backend(),
            &test_env::mtp_model_path(),
            &LlamaModelParams::default().with_load_mtp(true),
        )
        .expect("load model with MTP tensors");
        let params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(256))
            .with_n_rs_seq(4);
        let target = model
            .new_context(test_env::backend(), params.clone())
            .expect("target");
        let pair = LinkedContexts::new(
            target,
            test_env::backend(),
            &model,
            params.with_context_type(LlamaContextType::Mtp),
        )
        .expect("linked draft");

        let bad = MtpSpeculativeParams {
            n_max: 1,
            n_min: 2,
            p_min: 0.0,
        };
        assert!(matches!(
            MtpSpeculative::from_linked(pair, bad),
            Err(MtpSpeculativeError::InvalidParams)
        ));

        let target = model
            .new_context(
                test_env::backend(),
                LlamaContextParams::default()
                    .with_n_ctx(std::num::NonZeroU32::new(256))
                    .with_n_rs_seq(4),
            )
            .expect("target");
        let pair = LinkedContexts::new(
            target,
            test_env::backend(),
            &model,
            LlamaContextParams::default()
                .with_n_ctx(std::num::NonZeroU32::new(256))
                .with_n_rs_seq(4)
                .with_context_type(LlamaContextType::Mtp),
        )
        .expect("linked draft");
        let mut spec = MtpSpeculative::from_linked(pair, MtpSpeculativeParams::default())
            .expect("mtp from linked");
        let tokens = model.vocab().tokenize(b"The quick brown fox", true, false);
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, true).unwrap();
        spec.target_context_mut()
            .decode(&mut batch)
            .expect("decode");
        spec.begin(&tokens).expect("begin");
        spec.process(&batch).expect("process");
        let _ = spec.draft(tokens.len() as i32, tokens[tokens.len() - 1], &tokens);
        spec.accept(0).expect("accept");
        // Dropping must free raw, then the draft, then the target.
        drop(spec);
    }

    /// "Multi-sequence batch rejected"
    #[test]
    fn multi_sequence_batch_rejected() {
        let mut batch = LlamaBatch::new(4, 2);
        batch.add(LlamaToken::new(1), 0, &[0, 1], true).unwrap();
        assert_eq!(validate_batch(&batch), Err(invalid()));

        let mut batch = LlamaBatch::new(4, 2);
        batch.add(LlamaToken::new(1), 0, &[1], true).unwrap();
        assert_eq!(validate_batch(&batch), Err(invalid()));

        let mut batch = LlamaBatch::new(4, 2);
        batch.add(LlamaToken::new(1), 0, &[], true).unwrap();
        assert_eq!(validate_batch(&batch), Err(invalid()));
    }

    /// "Empty batch rejected"
    #[test]
    fn empty_batch_rejected() {
        let batch = LlamaBatch::new(4, 1);
        assert_eq!(validate_batch(&batch), Err(invalid()));
    }

    /// "get_one batch rejected"
    #[test]
    fn get_one_batch_rejected() {
        let tokens = [LlamaToken::new(1), LlamaToken::new(2)];
        let batch = LlamaBatch::get_one(&tokens).unwrap();
        assert_eq!(validate_batch(&batch), Err(invalid()));
    }

    #[test]
    fn explicit_single_sequence_batch_accepted() {
        let mut batch = LlamaBatch::new(4, 1);
        batch.add(LlamaToken::new(1), 0, &[0], false).unwrap();
        batch.add(LlamaToken::new(2), 1, &[0], true).unwrap();
        assert_eq!(validate_batch(&batch), Ok(()));
    }

    /// "Prompt batch processed"
    #[test]
    #[ignore = "needs LLAMA_TEST_MTP_MODEL"]
    fn prompt_batch_processed() {
        use crate::context::params::{LlamaContextParams, LlamaContextType};
        use crate::model::params::LlamaModelParams;
        use crate::model::LlamaModel;
        use crate::test_env;

        let path = test_env::mtp_model_path();
        let model = LlamaModel::load_from_file(
            test_env::backend(),
            &path,
            &LlamaModelParams::default().with_load_mtp(true),
        )
        .expect("load model with MTP tensors");
        let params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(256))
            .with_n_rs_seq(4);
        let mut target = model
            .new_context(test_env::backend(), params.clone())
            .expect("target context");
        let draft = model
            .new_context(
                test_env::backend(),
                params.with_context_type(LlamaContextType::Mtp),
            )
            .expect("draft context");

        let tokens = model.vocab().tokenize(b"The quick brown fox", true, false);
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, false).unwrap();
        target.decode(&mut batch).expect("decode prompt");

        let mut spec = MtpSpeculative::new(target, draft, MtpSpeculativeParams::default())
            .expect("mtp speculative");
        spec.begin(&tokens).expect("begin");
        spec.process(&batch).expect("process prompt batch");
    }

    /// The state of a speculative object can be read and put back, and `begin` starts a
    /// second request on the same object.
    #[test]
    #[ignore = "needs LLAMA_TEST_MTP_MODEL"]
    fn state_round_trips_and_begin_restarts() {
        use crate::context::params::{LlamaContextParams, LlamaContextType};
        use crate::model::params::LlamaModelParams;
        use crate::model::LlamaModel;
        use crate::test_env;

        let path = test_env::mtp_model_path();
        let model = LlamaModel::load_from_file(
            test_env::backend(),
            &path,
            &LlamaModelParams::default().with_load_mtp(true),
        )
        .expect("load model with MTP tensors");
        let params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(256))
            .with_n_rs_seq(4);
        let mut target = model
            .new_context(test_env::backend(), params.clone())
            .expect("target context");
        let draft = model
            .new_context(
                test_env::backend(),
                params.with_context_type(LlamaContextType::Mtp),
            )
            .expect("draft context");

        let tokens = model.vocab().tokenize(b"The quick brown fox", true, false);
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, true).unwrap();
        target.decode(&mut batch).expect("decode prompt");

        let mut spec = MtpSpeculative::new(target, draft, MtpSpeculativeParams::default())
            .expect("mtp speculative");
        spec.begin(&tokens).expect("begin");
        spec.process(&batch).expect("process prompt batch");

        let state = spec.state().expect("get state");
        println!(
            "speculative state: {:?} bytes",
            state.as_ref().map(Vec::len)
        );
        if let Some(bytes) = &state {
            spec.set_state(bytes).expect("set state");
        }

        // A second request on the same object.
        spec.target_context_mut().clear_kv_cache();
        spec.draft_context_mut().clear_kv_cache();
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, true).unwrap();
        spec.target_context_mut()
            .decode(&mut batch)
            .expect("decode again");
        spec.begin(&tokens).expect("begin a second request");
        spec.process(&batch).expect("process again");
    }
}
