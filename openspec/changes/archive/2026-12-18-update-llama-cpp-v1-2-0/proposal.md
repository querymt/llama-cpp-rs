# Proposal

## Why

The vendored llama.cpp is pinned at `b13075` (v1.1.1 + 98 commits). Upstream released v1.2.0 (`7b923e6`, nightly `b13368`). The release adds little C API, but it changes behaviour that the safe crate must handle:

- A draft context created with `ctx_other` now shares its target's compute buffers.
- Upstream aborts when a target context is freed before its draft.
- mtmd now decodes images with a compiled Wuffs library instead of header-only stb.
- The Vulkan backend now builds shaderc from source instead of using `glslc`.

Users have said breaking changes are acceptable in this update, so we can also fix the unsound parts of the current API instead of only documenting them.

## What Changes

- Pin `llama-cpp-sys-2/llama.cpp` to tag `v1.2.0` (`7b923e60af99239b876f33c192b736623ab573cf`, the same commit as `b13368`) and regenerate the bindings.
- Build script:
  - Link the vendored `vendor-wuffs` static library for static `mtmd` builds, the same way `vendor-hash` is linked today.
  - Vulkan: remove the Android `glslc`/`SPIRV-Headers` requirements, which upstream no longer uses.
  - Vulkan: forward `GGML_VULKAN_SHADERC_SOURCE_DIR` so builds can avoid upstream's build-time download of shaderc.
- **BREAKING** Remove `LlamaModel::new_context_with_ctx_other`. It returns a `Send` context that is not tied to its target. On v1.2.0, using such a pair from two threads at once is a data race on shared compute buffers. Dropping the target first aborts the process.
- Add `LinkedContexts<'model>`, which owns a target context and a draft context linked to it through `ctx_other`. It:
  - allows mutable access to only one context at a time;
  - always frees the draft first.
- **BREAKING** `MtpSpeculative` frees its draft context before its target. It gains a `from_linked` constructor that takes a `LinkedContexts`.
- Fix `LlamaVocab::detokenize_into`. Upstream returns `INT32_MIN` when the result would overflow `int32_t`, and the crate currently negates that value, which overflows. The crate now panics with a clear message, the same way `token_to_piece_into` already does.
- Add `LlamaModel::n_layer_swa()`, which wraps `llama_model_n_layer_swa`.
- Add `LlamaFtype::MostlyPtq1_0` and `GgmlType::Ptq1_0`, the new ternary quantization type with groups of 128.
- **BREAKING** Add `MtmdGenAudioType::Reverb`, and mark `MtmdGenAudioType` and `DflashVariant` `#[non_exhaustive]` so that future upstream values do not break callers.
- Add `MtmdHelperOptions` with `audio_resample_sinc`, plus `MtmdBitmap::from_file_with_options` / `from_buffer_with_options`. The existing constructors keep upstream defaults.
- Update the mtmd docs: images are now decoded by Wuffs (jpg, png, gif, bmp, tga, pnm). webp is no longer listed, because it needs ffmpeg, which this crate does not build.
- Out of scope:
  - server, service-mode and UI changes;
  - `common_params` fields (`chat_input_special`, `service_sock`);
  - `common_get_gguf_info` and decision models;
  - ggml scheduler and allocator child APIs, and `ggml_set_compute_type`;
  - mtmd video options (`no_pixel_aspect`, stored size), because `MTMD_VIDEO` is not built;
  - the prebuilt-linking change's tag file;
  - crate version bumps.

## Capabilities

### New Capabilities
- `model-introspection`: read-only queries on a loaded model's architecture, starting with the sliding-window layer count.
- `detokenization`: converting token lists back to bytes, including how the crate behaves when the output overflows.

### Modified Capabilities
These capabilities are defined by the in-flight change `update-llama-cpp-v1-1-0`, which must be archived before this one.
- `vendored-llama-cpp`:
  - the pinned release changes to v1.2.0;
  - the new-symbol checks in the bindings change;
  - new requirements for linking the image decoder and for offline Vulkan shader-compiler sources.
- `speculative-draft-models`:
  - the DFlash variant enum becomes non-exhaustive;
  - new requirements for linked draft/target contexts and for freeing the draft first.
- `model-quantization`: the PTQ1_0 file and tensor types.
- `multimodal-media`:
  - the audio-generation type gains Reverb and becomes non-exhaustive;
  - new helper decoding options;
  - documented image formats.

## Impact

- **Code**:
  - `llama-cpp-sys-2/llama.cpp` (submodule), `llama-cpp-sys-2/src/*.rs` (bindings), `llama-cpp-sys-2/build.rs`
  - `llama-cpp-2/src/{model.rs, speculative.rs, vocab.rs, quantize.rs, mtmd.rs, lib.rs}`
  - a new `llama-cpp-2/src/context/linked.rs`
- **Public API (breaking)**:
  - `new_context_with_ctx_other` is removed;
  - `MtmdGenAudioType` and `DflashVariant` become `#[non_exhaustive]`, so exhaustive matches need a wildcard arm;
  - `detokenize_into` now panics on overflow instead of misbehaving.
- **Public API (additive)**: `LinkedContexts`, `MtpSpeculative::from_linked`, `n_layer_swa`, the PTQ1_0 variants, `MtmdGenAudioType::Reverb`, `MtmdHelperOptions`, and the `*_with_options` bitmap constructors.
- **Build**:
  - Vulkan builds now need network access (or `GGML_VULKAN_SHADERC_SOURCE_DIR`), CMake ≥ 3.22.1, and noticeably more build time.
  - Android Vulkan no longer needs `glslc` or SPIRV-Headers.
  - The packaged crate grows by about 1.8 MB of uncompressed Wuffs source.
- **Runtime**: setting `LLAMA_SHARE_COMPUTE_BUFFERS=0` disables upstream's compute-buffer sharing. The drop-order and exclusivity guarantees hold either way.
