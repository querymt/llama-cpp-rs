# Proposal

## Why

The vendored llama.cpp is pinned at `v1.2.0`. Upstream nightly `b13435` (`0c93da0d7`, 67 commits later) adds `--moe-cache-fit`, which picks the MoE cache arguments from free device memory and the CPUs. Today a user of this crate has to choose the expert placement, cache size, batch sizes and load mode by hand, and there is no way to call upstream's heuristic. The same range also adds a compute-sharing flag to the memory fit, which the crate currently leaves at "not shared", so a fit with linked contexts reserves more device memory than the pair uses.

The crate also lacks a few parameters that matter for these features or that upstream has had for a while (`use_extra_bufts`, `check_tensors`, the output-count limits). This change adds them while the parameter surface is being touched.

## What Changes

- Pin `llama-cpp-sys-2/llama.cpp` to the nightly tag `b13435` (`0c93da0d76cbbb62489684e048407cfeff73bd31`) and regenerate the bindings. `b13435` is a pre-release; there is no `v1.x` tag after `v1.2.0`.
- Add `LlamaModelParams::fit_moe_cache`, which wraps upstream's `common_moe_cache_fit`. It picks, for the parameters the caller did not set:
  - whether the experts stay in host memory;
  - the MoE cache size;
  - the batch and ubatch sizes;
  - the load mode;
  - the thread counts (only when a CPU share is given).

  It returns a `MoeCacheFitReport` with every value it chose. It supports a target model alone, a target with an MTP context, and a target with a separate draft model.
- Add `MoeCacheFitOptions` (margins, whether `fit_params` follows, the draft, and which parameters to keep even when they hold their default value).
- **BREAKING** `FitExtraModel` gains `shares_compute` and becomes `#[non_exhaustive]` with a `new` constructor. Callers that build it with a struct literal move to the constructor. When `shares_compute` is set, the fit counts the larger of the two compute buffers once instead of adding them.
- Add `LlamaModelParams::{with_use_extra_bufts, use_extra_bufts, with_check_tensors, check_tensors}`.
- Add `LlamaContextParams::{with_n_outputs_max, n_outputs_max, with_n_outputs_max_per_seq, n_outputs_max_per_seq}`.
- Add `QuantizeParams::with_dkl_probes` and `DklProbe`, the measured delta-KL rows that the target-bpw / target-size search can use (`llama_model_quantize_params::dkl_probes`).
- Add `LlamaContext::state_seq_compat_id()`, which identifies the sequence-state layout of a context so that callers can check a saved sequence state before loading it.
- Add `llama_cpp_2::memory_available()`, the RAM the system can give without swapping, with the cgroup limit applied.
- Add `LlamaModel::lazy_size()`, the bytes of host tensors that are read on demand from the mapped file.
- Update the docs of `with_moe_cache_cpu_share`: upstream can now compute the CPU share within the graph, under conditions the docs must name.
- Document that an `opencl` build for Android arm64 now downloads Qualcomm's Adreno kernel library at build time, and forward `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH` so offline builds can turn it off.
- Out of scope:
  - a memory dry-run API over `common_get_device_memory_data`;
  - `llama_set_embeddings_layer_inp_attn` (used inside upstream's DFlash helper), `llama_get_compute_shareable` and the MoE borrow queries (inputs of the fit, not user parameters);
  - decision-model calibration tables;
  - loading delta-KL probe rows from an imatrix file (`common_imatrix_load`); callers pass the rows;
  - the context eval callback and the context abort callback;
  - server-only parameters (`--cache-disk*`) and imatrix-tool parameters (`--dkl-probe`, `--probe-chunks`);
  - a typed reason for "nothing changed" from `fit_moe_cache`; upstream reports it only in its log;
  - crate version bumps.

## Capabilities

### New Capabilities
- `device-memory-fitting`: choosing model and context parameters from the memory and CPUs of the machine before a model is loaded. Starts with the MoE cache argument fit, compute-buffer sharing in the layer fit, and the available-RAM query.
- `model-params`: the public builder surface for model loading parameters, starting with the extra-buffer-type and tensor-validation switches.

### Modified Capabilities
- `vendored-llama-cpp`:
  - the pin changes to `b13435`;
  - the new-symbol checks in the bindings change;
  - a new requirement for turning off the OpenCL kernel-library download.
- `context-params`: new requirement for the output-count limits.
- `model-quantization`: new requirement for measured delta-KL probe rows.
- `context-state-persistence`: new requirement for the sequence-state compatibility id.
- `model-introspection`: new requirement for the on-demand tensor size. This capability is defined by the in-flight change `update-llama-cpp-v1-2-0`, which must be archived before this one.

## Impact

- **Code**:
  - `llama-cpp-sys-2/llama.cpp` (submodule), `llama-cpp-sys-2/src/*.rs` (bindings), `llama-cpp-sys-2/build.rs`, `llama-cpp-sys-2/wrapper_common.{h,cpp}`
  - `llama-cpp-2/src/{lib.rs, model.rs, quantize.rs, test_env.rs}`, `llama-cpp-2/src/model/params.rs`, `llama-cpp-2/src/context/{params/get_set.rs, session.rs}`
  - a new `llama-cpp-2/src/model/params/moe_cache_fit.rs`
- **Public API (breaking)**: `FitExtraModel` can no longer be built with a struct literal.
- **Public API (additive)**: everything else listed above. `fit_moe_cache`, `memory_available`, `state_seq_compat_id` and `lazy_size` need the `common` feature, because they are reached through the C++ wrapper.
- **Behaviour inherited from upstream** (no crate change, listed for the PR description):
  - LoRA adapters with a wrong expert count are rejected at load;
  - the target-bpw type allocation changed, so the same quantization settings can give a different file;
  - mmap prefetch is off for models larger than RAM;
  - a unified KV cache reserves memory by its stream count.
- **Build**: `opencl` builds for Android arm64 try a download from `softwarecenter.qualcomm.com`; a failed download is not fatal. No new link libraries.
- **Verification limit**: the load-mode choice, the larger ubatch and the in-graph CPU share only happen on CUDA (and HIP for the ubatch). They cannot be exercised on the maintainer's Apple-silicon machine.
- **Stability**: `fit_moe_cache` and three queries use upstream's `src/llama-ext.h`, which upstream marks as a staging header that may break between releases.
