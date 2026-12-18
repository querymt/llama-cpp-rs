# Proposal

## Why

The vendored llama.cpp submodule is pinned at v0.9.0. Upstream v1.0.0 removed many deprecated C APIs that `llama-cpp-2` still calls, and v1.1.0 (the latest release) deprecates the classic `llama_batch` / `llama_decode` / `llama_encode` path in favour of `llama_batch_ext` + `llama_process`. Updating now keeps the crates buildable against current upstream, and exposes new upstream features users have asked for: DFlash draft-model introspection, the extended quantization parameters, and standalone multimodal helpers.

## What Changes

- Pin the `llama-cpp-sys-2/llama.cpp` submodule to tag `v1.1.0` (commit `171527522610996f5f0acf12334e185156ca8f44`) and regenerate the bindgen output, following `CONTRIBUTING.md`.
- Adapt `wrapper_common.cpp` to the new `common_fit_params(std::vector<std::string> paths_model, …)` signature. Keep the exported `llama_rs_fit_params` C signature unchanged.
- Replace every removed upstream call (`llama_load_model_from_file`, `llama_new_context_with_model`, `llama_free_model`, `llama_n_ctx_train`, `llama_n_embd`, `llama_save_session_file`, `llama_load_session_file`, `llama_get_state_size`, `llama_copy_state_data`, `llama_set_state_data`) with its supported successor. Public Rust behaviour stays the same.
- **BREAKING**: Remove `LlamaContextParams::with_defrag_thold` and `LlamaContextParams::defrag_thold`, because upstream removed the `defrag_thold` field.
- Migrate batch processing off the deprecated API:
  - `LlamaContext::decode` / `encode` submit work through `llama_batch_ext` + `llama_process`.
  - `LlamaBatch` becomes a Rust-owned buffer with the same public construction and add API.
- **BREAKING**: Add an `InvalidBatch(InvalidBatchReason)` variant to `DecodeError` and `EncodeError` for batches rejected before submission. The reasons are: more tokens than the context's `n_batch`, a token outside the vocabulary, a sequence id out of range, a token with no sequence, or another entry the extended batch API refuses. `DecodeError`, `EncodeError` and `InvalidBatchReason` become `#[non_exhaustive]`, so later variants are not breaking.
- Change the internal MTP speculative wrapper so it no longer takes a `llama_batch`. `MtpSpeculative::process` keeps its public signature and keeps rejecting batches without explicit positions (such as `get_one` batches), as it does today.
- Add `LlamaModel::dflash_variant()` and `LlamaModel::dflash_selector_top_k()`, plus a `DflashVariant` enum.
- Add a `quantize` module: a safe `QuantizeParams` builder covering all `llama_model_quantize_params` fields (including the new target-bpw / target-size / state-file / exclude / abort-callback / activations / statistics fields), an `LlamaFtype` enum, a `GgmlType` enum covering every v1.1.0 tensor type, and `model_quantize()`.
- Add standalone mtmd APIs, behind the `mtmd` feature:
  - `MtmdBitmap::set_transcript`
  - audio-generation model info, predefined voice names and voice bitmaps, and letter-to-sound (g2p)
  - media metadata probing
  - a streaming `MtmdResampler`
- Out of scope:
  - the mtmd low-level `mtmd_gen_state` / `mtmd_gen_audio_process` API, the `mtmd_helper_gen_audio_*` TTS pipeline, and custom video decoders
  - new NextN / embeddings-row APIs
  - `llama_model_meta_arr_*`
  - `moe_cache_cpu_share`
  - crate version bumps

## Capabilities

### New Capabilities
- `vendored-llama-cpp`: which llama.cpp release the sys crate builds, how bindings are produced, and the guarantee that the safe crate only uses supported upstream entry points (model load/free, context creation, fit params).
- `batch-processing`: building token batches and submitting them for decode/encode, including capacity, position and output semantics, and error reporting.
- `context-state-persistence`: saving and restoring context and session state to memory and to files.
- `context-params`: the context parameter builder surface, including removal of parameters dropped upstream.
- `speculative-draft-models`: MTP speculative drafting integration and DFlash draft-model introspection.
- `model-quantization`: quantizing a GGUF model file with fully configurable quantization parameters.
- `multimodal-media`: standalone mtmd helpers for media metadata, audio resampling, bitmap transcripts, and audio-generation model introspection.

### Modified Capabilities
(none, because no specs exist yet under `openspec/specs/`)

## Impact

- **Code**:
  - `llama-cpp-sys-2/llama.cpp` (submodule)
  - `llama-cpp-sys-2/src/*.rs` (regenerated bindings)
  - `llama-cpp-sys-2/wrapper_common.{h,cpp}`
  - `llama-cpp-2/src/{model.rs, context.rs, llama_batch.rs, speculative.rs, lib.rs, mtmd.rs}`
  - `llama-cpp-2/src/context/{session.rs, params/get_set.rs}`
  - a new `llama-cpp-2/src/quantize.rs`
  - the examples, if any of them are affected
- **Public API**: breaking removals of the `defrag_thold` accessors, the new `InvalidBatch` variant, and `#[non_exhaustive]` on `DecodeError` and `EncodeError` (exhaustive matches need a wildcard arm). `LlamaBatch` loses its `pub(crate) llama_batch` field (internal only) and no longer frees memory through llama.cpp. `decode` and `encode` never modify the batch they are given. Several new public types and functions are added.
- **Build**: compiles a newer llama.cpp. The CMake options used by `build.rs` need re-checking against v1.1.0, and new optional upstream components (`LLAMA_SUBPROCESS`, `LLAMA_BUILD_UI`, `LLAMA_CONNECT`) are forced off.
- **Versioning**: crate versions are intentionally left unchanged in this change. The release process publishes it as a 0.1.x version, which Cargo treats as compatible with earlier 0.1.x releases, so `cargo update` will pull the breaking changes into downstream builds. The release notes must list them.
