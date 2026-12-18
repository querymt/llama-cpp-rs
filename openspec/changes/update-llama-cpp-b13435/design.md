# Design

## Context

See `proposal.md` for the motivation. The facts below were read from the upstream sources between the current pin (`v1.2.0`, `7b923e6`) and `b13435` (`0c93da0d7`), or from this repository.

- **Header delta.**
  - `include/llama.h` adds `struct llama_model_probe_data { name, type, dkl }` and `llama_model_quantize_params::dkl_probes`, a pointer to an array that ends with an entry whose `name` is null. Nothing else changes in `llama.h`, `ggml.h`, `mtmd.h` or `mtmd-helper.h` that the crate uses.
  - `common/fit.h` adds `shares_compute` to `common_fit_extra_model`, and four fields to `common_device_memory_data`.
  - `common/common.h` adds `common_moe_cache_fit(common_params &)`, `common_params::moe_cache_fit`, `common_params::moe_cache_fit_keep` (six flags) and `common_params_speculative_draft::ctx_paired`.
  - `src/llama-ext.h` adds `llama_get_memory_available`, `llama_model_lazy_size`, `llama_state_seq_compat_id` and several queries the fit uses. The header says it is a staging header: C++ is allowed and it may break between releases. Its functions have C++ linkage.
- **`common_moe_cache_fit`** (`common/common.cpp`, about 450 lines):
  - returns `void`. It reports its choices and its reasons only through `common_log`, which writes to stderr and does not go through `llama_log_set`.
  - returns early with nothing changed when: the split mode is tensor parallelism, the measurement throws, there is no device, the model has no experts, or the model fits. It restores every parameter when it finds no room for a cache.
  - reads `params.fit_params` (default `true`) to decide how an unset context size is measured with more than one sequence.
  - decides what the caller set like this:
    - placement: `tensor_buft_overrides[0].pattern != nullptr`;
    - cache size: `moe_cache_size != 0`;
    - ubatch and batch: the keep flag, or a value different from the `common_params` default (512 and 2048, the same as `llama_context_default_params`);
    - load mode, threads, threads-batch: the keep flag only.
  - measures with `common_get_device_memory_data`, which swaps the process-global llama logger, like `common_fit_params` does.
  - measures a draft through `common_base_params_to_speculative(params)`. That copies the target's parameters and overrides only: the model files, `n_gpu_layers`, the devices, the tensor overrides, the ubatch, the KV types and the threads of `params.speculative.draft`.
  - writes the expert override as `llm_ffn_exps_cpu_override()`. Its pattern is `LLM_FFN_EXPS_REGEX`, the same string as the literal in `add_cpu_moe_override` (`params.rs:381`).
- **`common_fit_params`** throws "tensor_buft_overrides already set by user" only in its layer-placement step. It returns earlier when the model already fits, which is the case after a successful MoE cache fit (upstream leaves 64 MiB of slack for this).
- **Current crate exposure.**
  - `fit_params` (`params.rs:575`) calls `llama_rs_fit_params` under `lock_logger()` (`lib.rs:677`).
  - `llama_rs_fit_params` (`wrapper_common.cpp:129`) value-initialises `common_fit_extra_model` and sets its fields by name, so it compiles against `b13435` with `shares_compute == false`.
  - `FitExtraModel` (`params.rs:243`) is a struct with four public fields.
  - `LlamaModelParams::default()` holds one terminator entry in `buft_overrides` and a null `params.tensor_buft_overrides`.
  - `wrapper_common.cpp` is compiled only with the `common` feature (`build.rs:492`). Its include path has the `llama.cpp` root, `common`, `include`, `ggml/include` and `vendor`, but not `src`.
  - `QuantizeParams` builds the C struct in `RawQuantizeParams::new` (`quantize.rs:~795`) from `llama_model_quantize_default_params()`, so the new field is null today and nothing breaks.
  - `enumflags2` is already a dependency (`token_type.rs`).
- **Build.**
  - Vulkan gains two sources and a linker export script; HIP gains a forced include. Both are inside upstream's CMake files.
  - `ggml-opencl/CMakeLists.txt` now fetches the Adreno binary kernel library for Android arm64 too (before: Windows arm64 only). `GGML_OPENCL_USE_ADRENO_BIN_KERNELS` and `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH` default to `ON`. A failed download prints a message and the backend uses its built-in kernels.
  - `llama-cpp-sys-2/Cargo.toml`'s `include` list covers every new file (`/llama.cpp/ggml`, `/llama.cpp/src`, `/llama.cpp/common`).
- **Test machines.** CI has no CUDA test job that loads a model. The maintainer's machine is Apple silicon with Metal, where the fit takes the non-CUDA branches.

## Goals / Non-Goals

**Goals:**
- The crate runs upstream's heuristic, not a copy of it, so a later pin picks up upstream's tuning without Rust changes.
- A caller can see every value the fit chose without reading stderr.
- A failed or no-op fit leaves the parameters usable for a normal load.

**Non-Goals:**
- Redirecting `common_log` into `tracing`.
- Measuring the best CPU share. Upstream does not do it either and points to `scripts/moe-cache-tune.py`.
- Setting the draft's devices, KV types, tensor overrides or threads separately from the target in the MoE cache fit.
- A wrapper translation unit that is built without the `common` feature.

## Decisions

### D1. Pin the nightly tag
Check out `b13435` in the submodule. The spec names the tag and the commit, as it did for `v1.2.0`.

*Alternative:* wait for the next `v1.x` tag. Rejected by the user: the MoE cache fit is the reason for the update.

### D2. Call upstream through a `common_params` round trip
Add `llama_rs_moe_cache_fit` to `wrapper_common.{h,cpp}`. It:

1. builds a `common_params` from the raw model and context parameters and a plain options struct (D3);
2. sets `moe_cache_fit = true` and calls `common_moe_cache_fit`;
3. writes the results into a plain output struct (D3). It does not write into the caller's `llama_model_params` or `llama_context_params`.

It catches every exception and returns a status: 0 = ran, 1 = bad arguments or exception.

*Alternatives:*
- Reimplement the heuristic in Rust over `common_get_device_memory_data`. Rejected: 450 lines that upstream changed five times within one PR, and the crate would drift at every pin.
- Ask upstream for an entry point that takes `llama_model_params` / `llama_context_params`. Not available today; nothing here blocks moving to it later.

### D3. Field mapping
The wrapper is the inverse of `common_model_params_to_llama` and `common_context_params_to_llama`. A comment above it lists the mapping, so that a later pin can be checked against those two functions.

| Into `common_params` | From |
|---|---|
| `model.path`, `model.shards` | first path, remaining paths |
| `devices` | `mparams.devices`, copied up to and including the null entry |
| `n_gpu_layers`, `main_gpu`, `split_mode`, `load_mode`, `lazy_mode`, `check_tensors`, `no_host`, `load_mtp` | the same `mparams` fields |
| `no_extra_bufts` | `!mparams.use_extra_bufts` |
| `tensor_split` | `mparams.tensor_split`, when it is not null |
| `kv_overrides`, `tensor_buft_overrides` | copied with their terminator; empty when the pointer is null |
| `n_ctx`, `n_batch`, `n_ubatch`, `n_outputs_max`, `n_outputs_max_per_seq`, RoPE and YaRN fields, pooling, attention and flash-attention types, `swa_full`, `kv_unified`, `cache_type_k/v`, `moe_cache_size`, `moe_cache_cpu_share` | the same `cparams` fields |
| `n_parallel` | `cparams.n_seq_max` |
| `cpuparams.n_threads`, `cpuparams_batch.n_threads` | `cparams.n_threads`, `cparams.n_threads_batch` |
| `embedding`, `no_kv_offload`, `no_op_offload`, `no_perf` | `cparams.embeddings`, `!offload_kqv`, `!op_offload`, `no_perf` |
| `fit_params`, `fit_params_target`, `verbosity`, `moe_cache_fit_keep`, `speculative` | the options struct (D4, D6) |

Not carried: `progress_callback` (it must not fire during measurement loads), `cb_eval`, the abort callback, the samplers, `ctx_other`, `vocab_only`, `no_alloc`, `ctx_type` and `n_rs_seq`. Upstream derives the last two from the speculative types, so a caller's own `n_rs_seq` on the target is not measured. The Rust docs say so.

Output struct: `experts_on_cpu` (the wrapper saw `tensor_buft_overrides[0]` go from empty to set), `moe_cache_size`, `n_batch`, `n_ubatch`, `load_mode`, `n_threads`, `n_threads_batch`. `n_threads_batch` is read back through the same `-1` rule as `common_context_params_to_llama`.

### D4. What counts as set by the caller
Rust has no record of which setters were called, so the wrapper derives upstream's keep flags:

| Keep flag | Set when |
|---|---|
| `load_mode` | `load_mode != LLAMA_LOAD_MODE_AUTO`, or the caller's keep flag |
| `threads` | `n_threads` differs from the default, or the caller's keep flag |
| `threads_batch` | `n_threads_batch` differs from the default, or the caller's keep flag |
| `n_ubatch`, `n_batch` | the caller's keep flag (upstream compares with the default itself) |
| `cpu_share` | `moe_cache_cpu_share != 0` |

Defaults come from `llama_model_default_params()` and `llama_context_default_params()` at call time. The caller's keep flags are `BitFlags<MoeCacheKeep>` (`enumflags2`) with `LoadMode`, `Threads`, `ThreadsBatch`, `Ubatch` and `Batch`.

*Alternative:* track "was set" inside `LlamaModelParams` and `LlamaContextParams`. Rejected: both wrap the raw C struct and `fit_params` already uses the "differs from default" rule, so two rules would exist side by side.

### D5. Rust API
New module `llama-cpp-2/src/model/params/moe_cache_fit.rs`, behind `common`, re-exported from `model::params`.

```rust
impl LlamaModelParams {
    pub fn fit_moe_cache(
        self: Pin<&mut Self>,
        paths: &[&CStr],
        cparams: &mut LlamaContextParams,
        options: &MoeCacheFitOptions<'_>,
    ) -> Result<MoeCacheFitReport, MoeCacheFitError>;
}
```

- The receiver and `paths` match `fit_params`, so one set of arguments serves both calls.
- `MoeCacheFitOptions` is `#[non_exhaustive]` with `Default` and `with_*` setters:
  - `margins: &[usize]`, the same per-device margins that `fit_params` takes. Empty means upstream's default of 1 GiB per device. A shorter list repeats its last entry, as upstream does.
  - `fit_after: bool`, default `true` (upstream's `--fit` default). It only matters for an unset context size with several sequences; `true` is the larger estimate.
  - `keep: BitFlags<MoeCacheKeep>`, default empty.
  - `draft: Option<MoeCacheFitDraft<'_>>` (D6).
  - `verbose: bool`, default `false`: measurement logs at debug level instead of errors only.
- `MoeCacheFitReport` is `#[non_exhaustive]`, `Debug + Clone + PartialEq`: `changed`, `experts_on_cpu`, `moe_cache_size`, `n_batch`, `n_ubatch`, `load_mode: LlamaLoadMode`, `n_threads`, `n_threads_batch`.
- `MoeCacheFitError`: `NoPaths` and `Failed` (wrapper status 1).

Rust applies the output struct itself:
- context values through the existing setters;
- the load mode through `with_load_mode`;
- the expert override through the same private path as `add_cpu_moe_override` (the crate's `'static` pattern, `push_buft_override`), only when `experts_on_cpu` is true. No pointer from the temporary `common_params` reaches Rust.

`changed` is computed in Rust by comparing the seven values before and after. The call holds `lock_logger()` for its whole duration, like `fit_params`.

*Alternative:* let the wrapper write into the raw structs. Rejected: the override buffer in `common_params` dies with the wrapper call, and Rust owns the override list.

### D6. Draft mapping
`MoeCacheFitDraft<'a>`, `#[non_exhaustive]`, built with:
- `MoeCacheFitDraft::mtp()`: sets `speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP }`. Upstream then loads the MTP tensors and measures an MTP context on the target's weights.
- `MoeCacheFitDraft::model(paths)`: sets `speculative.draft.mparams.path` and `.shards`, so `has_dft()` is true.
- `.with_paired(bool)` → `speculative.draft.ctx_paired`. Set it when the draft context is created with `LinkedContexts`.
- `.with_n_gpu_layers(i32)` and `.with_n_ubatch(u32)` → the same fields of `speculative.draft`.

Everything else of the draft follows the target, which is how upstream derives it.

*Alternative:* take a full `LlamaModelParams` / `LlamaContextParams` for the draft, like `FitExtraModel`. Rejected: `common_moe_cache_fit` builds the draft's parameters itself and would ignore most of them.

### D7. Logging
The decision block and the reasons for "nothing changed" stay on stderr through `common_log`, as `fit_params`' warnings do today. The report is the supported way to read the result. The docs of `fit_moe_cache` say where the reasons appear.

### D8. `FitExtraModel`
Add `shares_compute: bool` to `llama_rs_fit_extra` and copy it into `common_fit_extra_model`. In Rust:
- mark `FitExtraModel` `#[non_exhaustive]`, keep its fields public for reading;
- add `FitExtraModel::new(paths, model_params, context_params)` with `shares_model == false` and `shares_compute == false`;
- add `with_shares_model(bool)` and `with_shares_compute(bool)`.

The only in-tree users are the tests in `params.rs`; they move to the constructor.

*Alternative:* add the field without `#[non_exhaustive]`. Rejected: struct literals break once now either way, and upstream added a field to this struct in two consecutive updates.

### D9. `llama-ext.h` queries
Three thin wrappers in `wrapper_common.{h,cpp}`, each one call into `llama-ext.h`:

| Wrapper | Rust | Returns |
|---|---|---|
| `llama_rs_memory_available()` | `llama_cpp_2::memory_available()` in `lib.rs` | `Option<u64>`, `None` for 0 |
| `llama_rs_state_seq_compat_id(ctx)` | `LlamaContext::state_seq_compat_id()` in `context/session.rs` | `u64` |
| `llama_rs_model_lazy_size(model)` | `LlamaModel::lazy_size()` in `model.rs` | `u64` |

All three are behind `common`. The wrapper includes `"llama.cpp/src/llama-ext.h"`; its own `#include "llama-arch.h"` resolves next to it and `"llama.h"` through the existing include path. If a compiler does not resolve it that way, add `llama_src.join("src")` to the include path in `build.rs:498`.

*Alternative:* bind the C++ symbols with bindgen. Rejected: the mangled names differ per platform, and the checked-in bindings are generated once.

### D10. Plain accessors
`with_use_extra_bufts` / `use_extra_bufts` and `with_check_tensors` / `check_tensors` go next to `no_host` in `params.rs`, and are added to the `Debug` output. `with_n_outputs_max` / `n_outputs_max` and `with_n_outputs_max_per_seq` / `n_outputs_max_per_seq` go after `n_rs_seq` in `get_set.rs`. Each gets a doctest in the style of its neighbours. The `use_extra_bufts` docs say that repacked weights cannot be read back, so the MoE cache does not cache their layers.

### D11. Delta-KL probe rows
`DklProbe { name: CString, ty: GgmlType, dkl: f64 }` with `DklProbe::new(name: &str, ty, dkl) -> Result<Self, QuantizeError>`, following `QuantizeTensorData`. `QuantizeParams` gains `dkl_probes: Vec<DklProbe>`, `with_dkl_probes` and `dkl_probes()`. `RawQuantizeParams` gains `_dkl_probes: Vec<llama_model_probe_data>` with a null-name end marker, and passes null for an empty list through `array_ptr`. Upstream throws for a repeated `(name, type)` row or a type out of range, and `llama_model_quantize` turns that into its error return, which is already `QuantizeError::Failed`.

### D12. Build script
In the `opencl` block of `build.rs` (line ~907), forward `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH` to CMake when it is set, with `cargo:rerun-if-env-changed`. Document the download in the `opencl` feature comment in `llama-cpp-sys-2/Cargo.toml` and in `llama-cpp-sys-2/README.md`. No other build change is expected; task 1.3 checks that.

### D13. Tests
- **No model needed:** `fit_moe_cache` with an empty path list; with a path that does not exist; with the tensor split mode. `FitExtraModel` constructor defaults and the `compile_fail` doctest. All accessor round trips and defaults. `DklProbe` creation and the raw-params layout. `memory_available()` on the host.
- **`#[ignore]`, existing variables:** `fit_moe_cache` on `LLAMA_TEST_MODEL` (no experts → unchanged); `check_tensors` load; `n_outputs_max` decode; compat id (equal, token-independent, differs with `n_rs_seq`); `lazy_size`; the repeated-probe-row error; `fit_params` with `shares_compute` on `LLAMA_TEST_MTP_MODEL`.
- **`#[ignore]`, new optional variable `LLAMA_TEST_MOE_MODEL`:** a mixture-of-experts GGUF. Report consistency, kept values, the draft variants, and the two-fit sequence. On a machine where the model fits in device memory these assert the "nothing changed" outcome; the "larger than device memory" scenario needs a machine where it does not.

## Risks / Trade-offs

- [The inverse mapping in D3 misses a field that upstream adds to `common_*_params_to_llama` later] → The mapping is one commented block, and the update checklist for each pin includes diffing those two functions. A missed field only affects the measurement, not the parameters that are loaded.
- [A nightly pin has less upstream testing than a release] → Run the full ignored suite serially and the three example smoke tests before merging; the previous nightly pin (`b13075`) used the same check.
- [`llama-ext.h` breaks at a later pin] → Only four call sites depend on it, each a one-line wrapper or the fit itself.
- [CUDA-only branches are not exercised locally] → Record in the PR which scenarios were not run. Nothing in the Rust code branches on the backend; the risk is in upstream's heuristic.
- [The fit runs up to about a dozen no-alloc loads] → Document that it reads the model metadata several times and should run once, directly before the load.
- [Free memory changes between the MoE cache fit and `fit_params`] → `fit_params` can then return `FitError::Failure`. The docs say that the parameters stay usable and the MoE cache choices stay in place.
- [`FitExtraModel` breaks downstream struct literals] → Listed as breaking in the PR, with the one-line migration.

## Migration Plan

Three commits, each building and passing `cargo test` on its own:

1. Submodule, bindings, build script.
2. Device-memory fitting: wrapper, `fit_moe_cache`, `FitExtraModel`, `memory_available`.
3. Other parameters and queries.

Rollback is a revert of the commits in reverse order; commit 1 can stay without the others.

Downstream migration: replace `FitExtraModel { paths, shares_model, model_params, context_params }` with `FitExtraModel::new(paths, model_params, context_params).with_shares_model(shares_model)`.

## Open Questions

- Does a static `opencl` build for Android need the fetched `libadreno-opencl-kernels.so` shipped next to the binary? It is loaded at run time and the backend works without it, so this does not change the tasks; record the answer in the README when someone builds for that target.
