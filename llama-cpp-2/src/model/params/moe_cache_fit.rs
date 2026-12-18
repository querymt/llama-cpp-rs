//! Picking the `MoE` cache arguments from the free device memory and the CPUs
//! ([`LlamaModelParams::fit_moe_cache`]).
//!
//! This wraps llama.cpp's `common_moe_cache_fit` (`--moe-cache-fit`). The heuristic is
//! upstream's, so a later llama.cpp release changes the choices without a change here.
//!
//! # What is chosen
//!
//! For every parameter the caller did not set, the fit chooses:
//!
//! | Choice | Rule |
//! |---|---|
//! | Expert placement | If the model does not fit in device memory with the margin, all expert tensors go to host memory (the override of [`LlamaModelParams::add_cpu_moe_override`]). A model that fits, or that has no experts, is left as it is. |
//! | Cache size | What the devices have left after the model, the context, the compute buffers and the margins, at most the size of the experts in host memory. |
//! | Ubatch size | The largest of 8192, 4096, 2048 and 1024 whose compute buffers cost at most half of the room of the cache (devices that lend compute buffers to the cache), or the batch size or 1024 when they cost at most a quarter. |
//! | Batch size | Grows with the ubatch size when it is not set and the devices lend compute buffers. |
//! | Load mode | CUDA only: direct I/O or no special mode, so that the host experts sit in pinned memory, when the RAM holds the host weights with 4 GiB to spare. |
//! | Thread counts | Only when a CPU share is set, on CUDA with one device: lowered so that 2 CPUs stay free for the CPU share within the graph. |
//! | CPU share | Never chosen. Upstream does not measure it; see `scripts/moe-cache-tune.py` in llama.cpp. |
//!
//! The fit needs the `common` feature, and reaches llama.cpp through its `src/llama-ext.h`
//! staging header, which may change between releases.

use enumflags2::{bitflags, BitFlags};

use super::{LlamaLoadMode, LlamaModelParams};
use crate::context::params::LlamaContextParams;
use std::ffi::{c_char, CStr};
use std::pin::Pin;

/// A parameter that [`LlamaModelParams::fit_moe_cache`] keeps even while it holds its default
/// value.
///
/// A parameter that differs from the llama.cpp default counts as set without being listed here.
/// The default load mode and the default thread counts can be kept this way; so can the batch
/// and ubatch sizes, which llama.cpp compares with its own defaults (2048 and 512).
#[bitflags]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MoeCacheKeep {
    /// Keep the load mode.
    LoadMode = 1 << 0,
    /// Keep the thread count.
    Threads = 1 << 1,
    /// Keep the batch thread count.
    ThreadsBatch = 1 << 2,
    /// Keep the ubatch size.
    Ubatch = 1 << 3,
    /// Keep the batch size.
    Batch = 1 << 4,
}

// `LLAMA_RS_MOE_CACHE_FIT_DRAFT_*` in `wrapper_common.h`.
const DRAFT_NONE: i32 = 0;
const DRAFT_MTP: i32 = 1;
const DRAFT_MODEL: i32 = 2;

#[derive(Copy, Clone, Debug)]
enum DraftKind<'a> {
    Mtp,
    Model(&'a [&'a CStr]),
}

/// A draft that [`LlamaModelParams::fit_moe_cache`] measures together with the target model.
///
/// Everything about the draft that is not set here follows the target: its devices, tensor
/// overrides, KV types and threads. Build it with [`MoeCacheFitDraft::mtp`] or
/// [`MoeCacheFitDraft::model`].
#[derive(Copy, Clone, Debug)]
#[non_exhaustive]
pub struct MoeCacheFitDraft<'a> {
    kind: DraftKind<'a>,
    paired: bool,
    n_gpu_layers: i32,
    n_ubatch: u32,
}

impl<'a> MoeCacheFitDraft<'a> {
    /// An MTP context on the target's weights. The target's MTP tensors are loaded and an MTP
    /// context is measured next to the target context.
    #[must_use]
    pub fn mtp() -> Self {
        Self {
            kind: DraftKind::Mtp,
            paired: false,
            n_gpu_layers: -1,
            n_ubatch: 0,
        }
    }

    /// A separate draft model, given by every file of the model in load order.
    #[must_use]
    pub fn model(paths: &'a [&'a CStr]) -> Self {
        Self {
            kind: DraftKind::Model(paths),
            paired: false,
            n_gpu_layers: -1,
            n_ubatch: 0,
        }
    }

    /// Set whether the draft context is created linked to the target context
    /// ([`LinkedContexts`](crate::context::linked::LinkedContexts)). The two then share compute
    /// buffers where they can, and the fit counts the shared buffers once. Default `false`.
    #[must_use]
    pub fn with_paired(mut self, paired: bool) -> Self {
        self.paired = paired;
        self
    }

    /// Set the number of draft model layers on the devices; `-1`, the default, lets llama.cpp
    /// choose. Only used for a separate draft model.
    #[must_use]
    pub fn with_n_gpu_layers(mut self, n_gpu_layers: i32) -> Self {
        self.n_gpu_layers = n_gpu_layers;
        self
    }

    /// Set the ubatch size of the draft context; `0`, the default, uses the target's.
    #[must_use]
    pub fn with_n_ubatch(mut self, n_ubatch: u32) -> Self {
        self.n_ubatch = n_ubatch;
        self
    }
}

/// Options of [`LlamaModelParams::fit_moe_cache`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MoeCacheFitOptions<'a> {
    margins: &'a [usize],
    fit_after: bool,
    keep: BitFlags<MoeCacheKeep>,
    draft: Option<MoeCacheFitDraft<'a>>,
    verbose: bool,
}

impl Default for MoeCacheFitOptions<'_> {
    fn default() -> Self {
        Self {
            margins: &[],
            fit_after: true,
            keep: BitFlags::empty(),
            draft: None,
            verbose: false,
        }
    }
}

impl<'a> MoeCacheFitOptions<'a> {
    /// Set the memory to leave free on each device, in bytes: the same margins that
    /// [`LlamaModelParams::fit_params`] takes. Empty, the default, means llama.cpp's default of
    /// 1 GiB per device. A list shorter than the device count repeats its last entry.
    #[must_use]
    pub fn with_margins(mut self, margins: &'a [usize]) -> Self {
        self.margins = margins;
        self
    }

    /// Set whether [`LlamaModelParams::fit_params`] follows the fit (default `true`, llama.cpp's
    /// `--fit` default). It only matters for a context size that is not set, with several
    /// sequences: `true` measures the larger estimate.
    #[must_use]
    pub fn with_fit_after(mut self, fit_after: bool) -> Self {
        self.fit_after = fit_after;
        self
    }

    /// Set the parameters to keep even while they hold their default value.
    #[must_use]
    pub fn with_keep(mut self, keep: impl Into<BitFlags<MoeCacheKeep>>) -> Self {
        self.keep = keep.into();
        self
    }

    /// Set the draft to measure together with the target.
    #[must_use]
    pub fn with_draft(mut self, draft: MoeCacheFitDraft<'a>) -> Self {
        self.draft = Some(draft);
        self
    }

    /// Set whether the measurement logs at debug level instead of errors only (default `false`).
    #[must_use]
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// The margins, in bytes per device.
    #[must_use]
    pub fn margins(&self) -> &[usize] {
        self.margins
    }

    /// Whether [`LlamaModelParams::fit_params`] follows the fit.
    #[must_use]
    pub fn fit_after(&self) -> bool {
        self.fit_after
    }

    /// The parameters that are kept while they hold their default value.
    #[must_use]
    pub fn keep(&self) -> BitFlags<MoeCacheKeep> {
        self.keep
    }

    /// The draft that is measured together with the target.
    #[must_use]
    pub fn draft(&self) -> Option<&MoeCacheFitDraft<'a>> {
        self.draft.as_ref()
    }

    /// Whether the measurement logs at debug level.
    #[must_use]
    pub fn verbose(&self) -> bool {
        self.verbose
    }
}

/// What [`LlamaModelParams::fit_moe_cache`] chose. Each value equals the one read from the
/// model or context parameters after the call.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct MoeCacheFitReport {
    /// Whether any of the values below differs from before the call.
    pub changed: bool,
    /// The call moved the experts to host memory, by adding the override of
    /// [`LlamaModelParams::add_cpu_moe_override`].
    pub experts_on_cpu: bool,
    /// The cache size in bytes ([`LlamaContextParams::moe_cache_size`]).
    pub moe_cache_size: usize,
    /// The logical batch size.
    pub n_batch: u32,
    /// The physical batch size.
    pub n_ubatch: u32,
    /// The load mode.
    pub load_mode: LlamaLoadMode,
    /// The thread count for generation.
    pub n_threads: i32,
    /// The thread count for batch processing.
    pub n_threads_batch: i32,
}

/// Why [`LlamaModelParams::fit_moe_cache`] failed. Every parameter is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MoeCacheFitError {
    /// The list of model files is empty.
    #[error("no model files were given")]
    NoPaths,
    /// llama.cpp returned an error or threw an exception.
    #[error("the MoE cache fit failed")]
    Failed,
}

impl LlamaModelParams {
    /// Picks the `MoE` cache arguments that the caller did not set, from the free device memory
    /// and the CPUs, with llama.cpp's heuristic (`--moe-cache-fit`). The choices are applied to
    /// these parameters and to `cparams`, in place. The weights are not allocated.
    ///
    /// The module documentation has one table of what is chosen. A parameter counts as set when it
    /// differs from the llama.cpp default; [`MoeCacheKeep`] marks the others. A tensor override or
    /// a cache size set before the call stays as it is.
    ///
    /// # Order
    ///
    /// Run this once, directly before the load: `fit_moe_cache`, then
    /// [`fit_params`](Self::fit_params), then load the model and create the context. The overrides
    /// and the cache size chosen here count as set for `fit_params`. Free memory can move between
    /// the two calls; `fit_params` can then return `FitError::Failure`, and the parameters stay
    /// usable with the `MoE` cache choices in place.
    ///
    /// # Cost and logs
    ///
    /// The fit reads the model metadata several times (up to about a dozen measurement loads
    /// without weights). It holds the crate's logger lock for its whole duration, like
    /// `fit_params`. The measurement logs go through the temporary logger of the fit. The decision
    /// block and the reasons for "nothing changed" (the model fits, it has no experts, the split
    /// mode is tensor parallelism, no device, no room for a cache, a model that cannot be read)
    /// are written by llama.cpp to its own log, which is stderr and does not go through
    /// [`send_logs_to_tracing`](crate::send_logs_to_tracing). The report is the supported way to
    /// read the result.
    ///
    /// # What is not measured
    ///
    /// A caller's own `n_rs_seq` on `cparams` is not measured: llama.cpp derives it from the
    /// draft. Set [`MoeCacheFitDraft::with_paired`] when the draft context is created with
    /// [`LinkedContexts`](crate::context::linked::LinkedContexts).
    ///
    /// ```no_run
    /// use llama_cpp_2::context::params::LlamaContextParams;
    /// use llama_cpp_2::model::params::{
    ///     LlamaModelParams, MoeCacheFitDraft, MoeCacheFitOptions, MoeCacheKeep,
    /// };
    /// use std::pin::pin;
    ///
    /// let path = c"model.gguf";
    /// let mut params = pin!(LlamaModelParams::default());
    /// let mut cparams = LlamaContextParams::default();
    /// let options = MoeCacheFitOptions::default()
    ///     .with_keep(MoeCacheKeep::Ubatch | MoeCacheKeep::Batch)
    ///     .with_draft(MoeCacheFitDraft::mtp());
    /// let report = params
    ///     .as_mut()
    ///     .fit_moe_cache(&[path], &mut cparams, &options)?;
    /// if report.changed {
    ///     println!("cache size: {} bytes", report.moe_cache_size);
    /// }
    /// # Ok::<(), llama_cpp_2::model::params::MoeCacheFitError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`MoeCacheFitError::NoPaths`] for an empty `paths`, and
    /// [`MoeCacheFitError::Failed`] when llama.cpp reports an error. A model that cannot be read,
    /// or one that has no room for a cache, is not an error: the report says that nothing
    /// changed.
    #[allow(clippy::too_many_lines)]
    pub fn fit_moe_cache(
        mut self: Pin<&mut Self>,
        paths: &[&CStr],
        cparams: &mut LlamaContextParams,
        options: &MoeCacheFitOptions<'_>,
    ) -> Result<MoeCacheFitReport, MoeCacheFitError> {
        if paths.is_empty() {
            return Err(MoeCacheFitError::NoPaths);
        }

        let path_ptrs: Vec<*const c_char> = paths.iter().map(|p| p.as_ptr()).collect();
        let draft_ptrs: Vec<*const c_char> = match options.draft.map(|d| d.kind) {
            Some(DraftKind::Model(draft_paths)) => draft_paths.iter().map(|p| p.as_ptr()).collect(),
            _ => Vec::new(),
        };
        let draft = options.draft;
        let (draft_kind, paired, draft_n_gpu_layers, draft_n_ubatch) = match draft {
            None => (DRAFT_NONE, false, -1, 0),
            Some(d) => (
                match d.kind {
                    DraftKind::Mtp => DRAFT_MTP,
                    DraftKind::Model(_) => DRAFT_MODEL,
                },
                d.paired,
                d.n_gpu_layers,
                d.n_ubatch,
            ),
        };
        if matches!(draft.map(|d| d.kind), Some(DraftKind::Model(p)) if p.is_empty()) {
            return Err(MoeCacheFitError::Failed);
        }

        let raw_options = llama_cpp_sys_2::llama_rs_moe_cache_fit_options {
            margins: options.margins.as_ptr(),
            n_margins: options.margins.len(),
            fit_after: options.fit_after,
            verbose: options.verbose,
            keep_load_mode: options.keep.contains(MoeCacheKeep::LoadMode),
            keep_threads: options.keep.contains(MoeCacheKeep::Threads),
            keep_threads_batch: options.keep.contains(MoeCacheKeep::ThreadsBatch),
            keep_ubatch: options.keep.contains(MoeCacheKeep::Ubatch),
            keep_batch: options.keep.contains(MoeCacheKeep::Batch),
            draft_kind,
            draft_paths: draft_ptrs.as_ptr(),
            n_draft_paths: draft_ptrs.len(),
            paired,
            draft_n_gpu_layers,
            draft_n_ubatch,
        };

        // What the parameters hold before the call.
        let load_mode_before = self.load_mode();
        let threads_before = cparams.context_params.n_threads;
        let threads_batch_before = Self::resolve_threads_batch(
            cparams.context_params.n_threads,
            cparams.context_params.n_threads_batch,
        );
        let size_before = cparams.moe_cache_size();
        let batch_before = cparams.n_batch();
        let ubatch_before = cparams.n_ubatch();

        let mut raw_result = llama_cpp_sys_2::llama_rs_moe_cache_fit_result {
            experts_on_cpu: false,
            moe_cache_size: 0,
            n_batch: 0,
            n_ubatch: 0,
            load_mode: llama_cpp_sys_2::llama_load_mode::from(load_mode_before),
            n_threads: 0,
            n_threads_batch: 0,
        };

        let status = {
            let _logger = crate::lock_logger();
            // SAFETY: every pointer is valid for the call. The raw params are only read.
            unsafe {
                llama_cpp_sys_2::llama_rs_moe_cache_fit(
                    path_ptrs.as_ptr(),
                    path_ptrs.len(),
                    &raw const self.params,
                    &raw const cparams.context_params,
                    &raw const raw_options,
                    &raw mut raw_result,
                )
            }
        };
        if status != 0 {
            return Err(MoeCacheFitError::Failed);
        }

        let report = MoeCacheFitReport {
            changed: false,
            experts_on_cpu: raw_result.experts_on_cpu,
            moe_cache_size: raw_result.moe_cache_size,
            n_batch: raw_result.n_batch,
            n_ubatch: raw_result.n_ubatch,
            load_mode: LlamaLoadMode::from(raw_result.load_mode),
            n_threads: raw_result.n_threads,
            n_threads_batch: raw_result.n_threads_batch,
        };
        let changed = report.experts_on_cpu
            || report.moe_cache_size != size_before
            || report.n_batch != batch_before
            || report.n_ubatch != ubatch_before
            || report.load_mode != load_mode_before
            || report.n_threads != threads_before
            || report.n_threads_batch != threads_batch_before;

        // Apply only what differs, so that a value that was not touched stays byte for byte.
        if report.experts_on_cpu {
            self.as_mut().add_cpu_moe_override();
        }
        if report.moe_cache_size != size_before {
            cparams.context_params.moe_cache_size = report.moe_cache_size;
        }
        if report.n_batch != batch_before {
            cparams.context_params.n_batch = report.n_batch;
        }
        if report.n_ubatch != ubatch_before {
            cparams.context_params.n_ubatch = report.n_ubatch;
        }
        if report.load_mode != load_mode_before {
            self.params.load_mode = report.load_mode.into();
        }
        if report.n_threads != threads_before {
            cparams.context_params.n_threads = report.n_threads;
        }
        if report.n_threads_batch != threads_batch_before {
            cparams.context_params.n_threads_batch = report.n_threads_batch;
        }

        Ok(MoeCacheFitReport { changed, ..report })
    }

    /// The batch thread count as llama.cpp reads it: `-1` follows the thread count.
    fn resolve_threads_batch(n_threads: i32, n_threads_batch: i32) -> i32 {
        if n_threads_batch == -1 {
            n_threads
        } else {
            n_threads_batch
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MoeCacheFitDraft, MoeCacheFitError, MoeCacheFitOptions, MoeCacheFitReport, MoeCacheKeep,
    };
    use crate::context::params::LlamaContextParams;
    use crate::model::params::{LlamaLoadMode, LlamaModelParams, LlamaSplitMode};
    use std::pin::pin;

    /// The seven values a fit can change, read from the parameters.
    fn snapshot(
        params: &LlamaModelParams,
        cparams: &LlamaContextParams,
    ) -> (usize, usize, u32, u32, LlamaLoadMode, i32, i32) {
        (
            params.tensor_buft_override_patterns().len(),
            cparams.moe_cache_size(),
            cparams.n_batch(),
            cparams.n_ubatch(),
            params.load_mode(),
            cparams.n_threads(),
            cparams.n_threads_batch(),
        )
    }

    fn assert_report_matches(
        report: &MoeCacheFitReport,
        params: &LlamaModelParams,
        cparams: &LlamaContextParams,
    ) {
        assert_eq!(report.moe_cache_size, cparams.moe_cache_size());
        assert_eq!(report.n_batch, cparams.n_batch());
        assert_eq!(report.n_ubatch, cparams.n_ubatch());
        assert_eq!(report.load_mode, params.load_mode());
        assert_eq!(report.n_threads, cparams.n_threads());
        assert_eq!(report.n_threads_batch, cparams.n_threads_batch());
        assert_eq!(
            report.experts_on_cpu,
            !params.tensor_buft_override_patterns().is_empty()
        );
    }

    #[test]
    fn options_default_to_upstream_defaults() {
        let options = MoeCacheFitOptions::default();
        assert!(options.margins().is_empty());
        assert!(options.fit_after());
        assert!(options.keep().is_empty());
        assert!(options.draft().is_none());
        assert!(!options.verbose());
        let options = options
            .with_keep(MoeCacheKeep::Ubatch | MoeCacheKeep::Batch)
            .with_draft(MoeCacheFitDraft::mtp().with_paired(true));
        assert!(options.keep().contains(MoeCacheKeep::Ubatch));
        assert!(options.keep().contains(MoeCacheKeep::Batch));
        assert!(!options.keep().contains(MoeCacheKeep::LoadMode));
        assert!(options.draft().is_some());
    }

    #[test]
    fn moe_cache_fit_empty_path_list() {
        let _ = crate::test_env::backend();
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let before = snapshot(&params, &cparams);
        let err = params
            .as_mut()
            .fit_moe_cache(&[], &mut cparams, &MoeCacheFitOptions::default())
            .expect_err("no paths cannot be fitted");
        assert_eq!(err, MoeCacheFitError::NoPaths);
        assert_eq!(snapshot(&params, &cparams), before);
    }

    #[test]
    fn moe_cache_fit_unreadable_model_file() {
        let _ = crate::test_env::backend();
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let before = snapshot(&params, &cparams);
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[c"/definitely/not/here.gguf"],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("an unreadable file is not an error");
        assert!(!report.changed);
        assert!(!report.experts_on_cpu);
        assert_eq!(snapshot(&params, &cparams), before);
        assert_report_matches(&report, &params, &cparams);
    }

    #[test]
    fn moe_cache_fit_tensor_split_mode() {
        let _ = crate::test_env::backend();
        let mut params = pin!(LlamaModelParams::default().with_split_mode(LlamaSplitMode::Tensor));
        let mut cparams = LlamaContextParams::default();
        let before = snapshot(&params, &cparams);
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[c"/definitely/not/here.gguf"],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("tensor parallelism is not an error");
        assert!(!report.changed);
        assert_eq!(snapshot(&params, &cparams), before);
    }

    #[test]
    fn moe_cache_fit_nothing_changed_reports_the_values_from_before() {
        let _ = crate::test_env::backend();
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default()
            .with_n_ubatch(256)
            .with_n_threads(3);
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[c"/definitely/not/here.gguf"],
                &mut cparams,
                &MoeCacheFitOptions::default()
                    .with_draft(MoeCacheFitDraft::model(&[c"/definitely/not/draft.gguf"])),
            )
            .expect("an unreadable file is not an error");
        assert!(!report.changed);
        assert_eq!(report.n_ubatch, 256);
        assert_eq!(report.n_threads, 3);
        assert_eq!(report.moe_cache_size, 0);
        assert_eq!(report.load_mode, LlamaLoadMode::Auto);
        assert_report_matches(&report, &params, &cparams);
    }

    // ---- live tests: need model files, see `crate::test_env` ----

    fn cstring(path: &std::path::Path) -> std::ffi::CString {
        std::ffi::CString::new(path.to_str().expect("utf8 path")).unwrap()
    }

    /// Whether the GGUF has bundled MTP tensors (`<arch>.nextn_predict_layers` above 0).
    fn has_mtp_head(model: &crate::model::LlamaModel) -> bool {
        (0..model.meta_count()).any(|i| {
            model
                .meta_key_by_index(i)
                .is_ok_and(|k| k.ends_with(".nextn_predict_layers"))
                && model
                    .meta_val_str_by_index(i)
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .is_some_and(|n| n > 0)
        })
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MODEL"]
    fn moe_cache_fit_model_without_experts() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::model_path());
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let before = snapshot(&params, &cparams);
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("fit runs");
        assert!(!report.changed, "{report:?}");
        assert_eq!(snapshot(&params, &cparams), before);
        assert_report_matches(&report, &params, &cparams);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MODEL"]
    fn moe_cache_fit_caller_placed_the_tensors() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::model_path());
        let mut params = pin!(LlamaModelParams::default());
        params
            .as_mut()
            .add_cpu_buft_override(c"\\.some_other_tensor");
        let patterns_before = params.tensor_buft_override_patterns();
        let mut cparams = LlamaContextParams::default();
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("fit runs");
        assert!(!report.experts_on_cpu);
        assert_eq!(params.tensor_buft_override_patterns(), patterns_before);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MTP_MODEL"]
    fn moe_cache_fit_mtp_draft_returns_a_report() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::mtp_model_path());
        let mut params = pin!(LlamaModelParams::default().with_load_mtp(true));
        let mut cparams = LlamaContextParams::default();
        let options = MoeCacheFitOptions::default().with_draft(MoeCacheFitDraft::mtp());
        let report = params
            .as_mut()
            .fit_moe_cache(&[path.as_c_str()], &mut cparams, &options)
            .expect("fit runs");
        assert_report_matches(&report, &params, &cparams);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL"]
    fn moe_cache_fit_moe_report_matches_the_parameters() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::moe_model_path());
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("fit runs");
        println!("moe_cache_fit report: {report:?}");
        assert_report_matches(&report, &params, &cparams);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL"]
    fn moe_cache_fit_moe_non_default_ubatch_kept() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::moe_model_path());
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default().with_n_ubatch(256);
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("fit runs");
        assert_eq!(cparams.n_ubatch(), 256);
        assert_eq!(report.n_ubatch, 256);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL"]
    fn moe_cache_fit_moe_default_value_marked_as_kept() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::moe_model_path());
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let ubatch = cparams.n_ubatch();
        let batch = cparams.n_batch();
        let options = MoeCacheFitOptions::default()
            .with_keep(MoeCacheKeep::LoadMode | MoeCacheKeep::Ubatch | MoeCacheKeep::Batch);
        let report = params
            .as_mut()
            .fit_moe_cache(&[path.as_c_str()], &mut cparams, &options)
            .expect("fit runs");
        assert_eq!(params.load_mode(), LlamaLoadMode::Auto);
        assert_eq!(cparams.n_ubatch(), ubatch);
        assert_eq!(cparams.n_batch(), batch);
        assert_eq!(report.load_mode, LlamaLoadMode::Auto);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL"]
    fn moe_cache_fit_moe_cpu_share_is_never_chosen() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::moe_model_path());
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("fit runs");
        assert_eq!(cparams.moe_cache_cpu_share(), 0.0);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL with an MTP head"]
    fn moe_cache_fit_moe_mtp_context_measured() {
        let _ = crate::test_env::backend();
        let moe = crate::test_env::moe_model_path();
        let model = crate::test_env::load_model(&moe);
        if !has_mtp_head(&model) {
            eprintln!("skipped: LLAMA_TEST_MOE_MODEL has no MTP head");
            return;
        }
        drop(model);
        let path = cstring(&moe);
        let fit = |draft: Option<MoeCacheFitDraft<'_>>| {
            let mut params = pin!(LlamaModelParams::default().with_load_mtp(draft.is_some()));
            let mut cparams = LlamaContextParams::default();
            let mut options = MoeCacheFitOptions::default();
            if let Some(draft) = draft {
                options = options.with_draft(draft);
            }
            params
                .as_mut()
                .fit_moe_cache(&[path.as_c_str()], &mut cparams, &options)
                .expect("fit runs")
        };
        let plain = fit(None);
        let with_mtp = fit(Some(MoeCacheFitDraft::mtp()));
        assert!(
            with_mtp.moe_cache_size <= plain.moe_cache_size,
            "with MTP {with_mtp:?}, without {plain:?}"
        );
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL and LLAMA_TEST_MODEL"]
    fn moe_cache_fit_moe_separate_draft_model_measured() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::moe_model_path());
        let draft_path = cstring(&crate::test_env::model_path());
        let draft_paths = [draft_path.as_c_str()];
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let options =
            MoeCacheFitOptions::default().with_draft(MoeCacheFitDraft::model(&draft_paths));
        let report = params
            .as_mut()
            .fit_moe_cache(&[path.as_c_str()], &mut cparams, &options)
            .expect("fit runs");
        assert_report_matches(&report, &params, &cparams);
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL"]
    fn moe_cache_fit_moe_both_fits_in_order() {
        use crate::model::LlamaModel;
        let backend = crate::test_env::backend();
        let moe = crate::test_env::moe_model_path();
        let path = cstring(&moe);
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("moe cache fit runs");
        let patterns = params.tensor_buft_override_patterns();
        let cache_size = cparams.moe_cache_size();
        let mut margins = vec![1usize << 30; crate::max_devices()];
        params
            .as_mut()
            .fit_params(
                &[path.as_c_str()],
                None,
                &mut cparams,
                &mut margins,
                512,
                llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR,
            )
            .expect("layer fit runs after the moe cache fit");
        assert_eq!(cparams.moe_cache_size(), cache_size);
        if report.experts_on_cpu {
            assert!(params
                .tensor_buft_override_patterns()
                .starts_with(&patterns));
        }
        let model = LlamaModel::load_from_file(backend, &moe, &params).expect("model loads");
        let _ctx = model
            .new_context(backend, cparams)
            .expect("context is created with the fitted parameters");
    }

    #[test]
    #[ignore = "live: needs LLAMA_TEST_MOE_MODEL"]
    fn moe_cache_fit_moe_larger_than_device_memory() {
        let _ = crate::test_env::backend();
        let path = cstring(&crate::test_env::moe_model_path());
        let mut params = pin!(LlamaModelParams::default());
        let mut cparams = LlamaContextParams::default();
        let report = params
            .as_mut()
            .fit_moe_cache(
                &[path.as_c_str()],
                &mut cparams,
                &MoeCacheFitOptions::default(),
            )
            .expect("fit runs");
        println!("moe_cache_fit outcome: {report:?}");
        if report.changed {
            assert!(report.experts_on_cpu);
            assert!(!params.tensor_buft_override_patterns().is_empty());
            assert!(cparams.moe_cache_size() > 0);
        } else {
            // "Model fits in device memory": nothing changed.
            assert!(!report.experts_on_cpu);
            assert_eq!(cparams.moe_cache_size(), 0);
        }
    }
}
