//! A draft context linked to a target context, for speculative decoding.
//!
//! llama.cpp v1.2.0 lets a draft context share compute buffers with a target context through
//! `ctx_other`. The target must outlive the draft: freeing the target first aborts the process
//! ("context has contexts waiting for it"). [`LinkedContexts`] owns both and frees the draft
//! first.
//!
//! The upstream environment variable `LLAMA_SHARE_COMPUTE_BUFFERS=0` turns the buffer sharing
//! off. This crate does not set it, because it is process-global and loses the memory savings.

use crate::context::params::LlamaContextParams;
use crate::context::LlamaContext;
use crate::llama_backend::LlamaBackend;
use crate::model::LlamaModel;
use crate::ptr::Ptr;
use crate::LlamaContextLoadError;

/// A target context and a draft context linked to it.
///
/// The fields are declared draft first, so Rust's declaration-order drop frees the draft before
/// the target. There is deliberately no `Drop` impl, which keeps destructuring possible (see
/// `MtpSpeculative::from_linked`).
///
/// The accessors hand out a `&mut` to one context at a time while borrowing the whole pair,
/// and there is deliberately no method that returns both `&mut` at once. The pair is `Send`
/// and not `Sync`.
#[derive(Debug)]
pub struct LinkedContexts<'model> {
    // Declared first: dropped first.
    draft: LlamaContext<'model>,
    target: LlamaContext<'model>,
}

/// The draft context could not be created. The target is given back.
#[derive(Debug)]
pub struct LinkedContextsError<'model> {
    /// The target context that was passed to [`LinkedContexts::new`].
    pub target: LlamaContext<'model>,
    /// Why the draft context could not be created.
    pub source: LlamaContextLoadError,
}

impl std::fmt::Display for LinkedContextsError<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "failed to create the linked draft context: {}",
            self.source
        )
    }
}

impl std::error::Error for LinkedContextsError<'_> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl<'model> LinkedContexts<'model> {
    /// Create a draft context from `draft_model`, linked to `target`.
    ///
    /// # Errors
    ///
    /// Returns a [`LinkedContextsError`] that gives `target` back when llama.cpp cannot
    /// create the draft context.
    #[allow(clippy::needless_pass_by_value, clippy::result_large_err)]
    pub fn new(
        mut target: LlamaContext<'model>,
        _: &LlamaBackend,
        draft_model: &'model LlamaModel,
        params: LlamaContextParams,
    ) -> Result<Self, LinkedContextsError<'model>> {
        let mut context_params = params.context_params;
        // FIXME(madsmtm): Use `.as_ptr()` after:
        // https://github.com/ggml-org/llama.cpp/pull/28316
        context_params.ctx_other = unsafe { target.context.as_mut_ptr_unsound() };
        // Unsoundness: See `LlamaModel::new_context`.
        let raw = unsafe {
            llama_cpp_sys_2::llama_init_from_model(
                draft_model.model.as_mut_ptr_unsound(),
                context_params,
            )
        };
        match Ptr::new(raw) {
            Some(raw) => Ok(Self {
                draft: LlamaContext::new(raw),
                target,
            }),
            None => Err(LinkedContextsError {
                target,
                source: LlamaContextLoadError::NullReturn,
            }),
        }
    }

    /// The target context.
    #[must_use]
    pub fn target(&self) -> &LlamaContext<'model> {
        &self.target
    }

    /// The target context, mutably. Borrows the whole pair.
    pub fn target_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.target
    }

    /// The draft context.
    #[must_use]
    pub fn draft(&self) -> &LlamaContext<'model> {
        &self.draft
    }

    /// The draft context, mutably. Borrows the whole pair.
    pub fn draft_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.draft
    }

    /// Takes the pair apart as `(draft, target)`.
    pub(crate) fn into_parts(self) -> (LlamaContext<'model>, LlamaContext<'model>) {
        (self.draft, self.target)
    }
}

/// Both contexts cannot be borrowed mutably at the same time:
///
/// ```compile_fail,E0499
/// # use llama_cpp_2::context::linked::LinkedContexts;
/// fn both(pair: &mut LinkedContexts<'_>) {
///     let target = pair.target_mut();
///     let draft = pair.draft_mut();
///     let _ = (target, draft);
/// }
/// ```
#[cfg(doctest)]
mod no_simultaneous_mutable_access {}

/// The free-standing paired-context constructor no longer exists; use [`LinkedContexts`]:
///
/// ```compile_fail,E0599
/// # use llama_cpp_2::context::params::LlamaContextParams;
/// # use llama_cpp_2::context::LlamaContext;
/// # use llama_cpp_2::llama_backend::LlamaBackend;
/// # use llama_cpp_2::model::LlamaModel;
/// fn paired(model: &LlamaModel, backend: &LlamaBackend, other: &LlamaContext<'_>) {
///     let _ = model.new_context_with_ctx_other(backend, LlamaContextParams::default(), other);
/// }
/// ```
#[cfg(doctest)]
mod free_standing_paired_context_unavailable {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama_batch::LlamaBatch;
    use crate::test_env;
    use std::num::NonZeroU32;

    static_assertions::assert_impl_all!(LinkedContexts<'static>: Send);
    static_assertions::assert_not_impl_any!(LinkedContexts<'static>: Sync);

    fn params() -> LlamaContextParams {
        LlamaContextParams::default().with_n_ctx(NonZeroU32::new(256))
    }

    /// "Create linked contexts" and "Drop linked contexts"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn create_use_and_drop_linked_contexts() {
        let model = test_env::load_model(&test_env::model_path());
        let backend = test_env::backend();
        let target = model.new_context(backend, params()).expect("target");
        let mut pair =
            LinkedContexts::new(target, backend, &model, params()).expect("linked draft");

        let tokens = model.vocab().tokenize(b"The quick brown fox", true, false);
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, true).unwrap();
        pair.target_mut().decode(&mut batch).expect("target decode");
        pair.draft_mut().decode(&mut batch).expect("draft decode");

        // The draft drops first; the process must not abort.
        drop(pair);
    }

    /// "Draft creation fails": the target comes back and still works.
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn draft_creation_failure_returns_the_target() {
        let model = test_env::load_model(&test_env::model_path());
        let backend = test_env::backend();
        let target = model.new_context(backend, params()).expect("target");
        let max_seq = u32::try_from(unsafe { llama_cpp_sys_2::llama_max_parallel_sequences() })
            .expect("fits");
        let err = LinkedContexts::new(
            target,
            backend,
            &model,
            params().with_n_seq_max(max_seq + 1),
        )
        .expect_err("too many sequences");

        let mut target = err.target;
        let tokens = model.vocab().tokenize(b"hello", true, false);
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, true).unwrap();
        target.decode(&mut batch).expect("target still decodes");
    }
}
