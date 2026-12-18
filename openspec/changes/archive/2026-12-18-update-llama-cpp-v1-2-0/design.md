# Design

## Context

See `proposal.md` for the motivation. All facts below were observed in the upstream sources between the current pin (`c0bdc415`, `b13075`) and `v1.2.0` (`7b923e6`), or in this repository.

- **Header delta is small.**
  - `llama.h` adds `llama_model_n_layer_swa` and `LLAMA_FTYPE_MOSTLY_PTQ1_0 = 143`.
  - `ggml.h` adds `GGML_TYPE_PTQ1_0 = 143`. `GGML_TYPE_COUNT` jumps from 44 to 144, so the type range now has a large gap.
  - `mtmd.h` adds `MTMD_GEN_AUDIO_TYPE_REVERB`.
  - `mtmd-helper.h`:
    - adds `audio_resample_sinc` to `mtmd_helper_init_opt`;
    - adds `no_pixel_aspect` to the video init params;
    - adds `stored_width`/`stored_height` to the video stream info.
  - `common/speculative.h` and `common/fit.h` are unchanged, so `wrapper_common.{h,cpp}` needs no change. The `common.h` changes (`chat_input_special`, `service_sock`, removed `ui_agent`, `is_enc_dec`) are not used by the wrapper.
- **Release-note items already in our pin.** #30523 (batch over `n_batch`/`n_ubatch` returns an error), #33802 (`llama_detokenize` returns `INT32_MIN` on overflow) and #33377 (mtmd `no_realloc`) all landed before `b13075`.
- **Shared compute buffers (#34202).**
  - `llama_context` now records `params.ctx_other` as `ctx_parent` for every architecture. Before, it was recorded only for architectures that read the parent's state.
  - When the backends and buffer types match, the draft's scheduler becomes a child of the parent's scheduler. The draft then registers itself in `parent->ctx_children`.
  - `~llama_context` runs `GGML_ASSERT(ctx_children.empty())`, so freeing a parent before its child **aborts the process**.
  - The contexts synchronize each other's schedulers (`sched_sync_family`) without a lock, so computing on both from two threads is a data race.
  - Sharing is skipped when:
    - the parent's MoE cache borrows its compute buffers;
    - pipeline parallelism is active;
    - the backends differ;
    - `LLAMA_SHARE_COMPUTE_BUFFERS=0` is set.
- **Current crate exposure.**
  - `LlamaModel::new_context_with_ctx_other(&self, &LlamaBackend, LlamaContextParams, &LlamaContext)` (`model.rs:514`) returns a plain `LlamaContext<'a>`. That context is `Send` and does not borrow the target after the call returns.
  - `MtpSpeculative` (`speculative.rs:52`) declares `target_context` before `draft_context`, so Rust drops the target first. With a linked draft on v1.2.0, that aborts.
  - Nothing else in the repository calls `new_context_with_ctx_other`.
- **Detokenize.** `detokenize_into` (`vocab.rs:~363`) computes `(-result) as usize` for any negative result. With `i32::MIN` this overflows: it panics in debug builds and wraps in release builds. `token_to_piece_into` (`vocab.rs:257`) already matches `i32::MIN` explicitly.
- **Image decoder.**
  - `vendor/stb` was an `INTERFACE` (header-only) target.
  - `vendor/wuffs` is a `STATIC` library (`vendor-wuffs`), linked `PRIVATE` into `mtmd`, and is not installed.
  - `build.rs:1181` already globs `build/vendor/hash/**` and links `vendor-hash` by hand for static `mtmd` builds. Wuffs needs the same treatment.
- **Vulkan.**
  - `ggml-vulkan/CMakeLists.txt` no longer calls `find_package(Vulkan COMPONENTS glslc)` or `find_package(SPIRV-Headers)`, and requires CMake 3.22.1.
  - `cmake/shaderc.cmake` builds shaderc as an `ExternalProject`. Its sub-build uses `FetchContent` to download shaderc, glslang, SPIRV-Tools and SPIRV-Headers tarballs (pinned by SHA-256), unless `GGML_VULKAN_SHADERC_SOURCE_DIR` points at a populated checkout.
  - In static builds without `GGML_BACKEND_DL`, the archive is installed as `libggml-vulkan-shaderc-combined`.
  - `GGML_VULKAN_SPIRV_INCLUDE_DIR` was removed.
  - `build.rs:854-920` (Android) still requires `VULKAN_GLSLC` (or `glslc` on `PATH`) and `SPIRV_HEADERS_DIR`. It also passes `Vulkan_GLSLC_EXECUTABLE` and `SPIRV-Headers_DIR`.
- **CI** (`.github/workflows/llama-cpp-rs-check.yml`) has no Vulkan or Android job, so Vulkan changes are checked by hand.

## Goals / Non-Goals

**Goals:**
- No safe-code path can drop a target context before a draft that references it, or use both at the same time.
- Static `mtmd` builds link on every supported OS without manual flags.
- Every new upstream enum value has a named variant, and the enums most likely to grow are `#[non_exhaustive]`.

**Non-Goals:**
- Exposing `llama_get_ctx_other`, or a general way to link arbitrary contexts outside `LinkedContexts`.
- Turning off upstream compute-buffer sharing.
- Adding CI jobs for Vulkan or Android.

## Decisions

### D1. `LinkedContexts<'model>` owns the pair; the old constructor is removed
New module `llama-cpp-2/src/context/linked.rs`:

```rust
pub struct LinkedContexts<'model> {
    draft: LlamaContext<'model>,   // declared first: dropped first
    target: LlamaContext<'model>,
}
impl<'model> LinkedContexts<'model> {
    pub fn new(target: LlamaContext<'model>, _: &LlamaBackend,
               draft_model: &'model LlamaModel, params: LlamaContextParams)
        -> Result<Self, LinkedContextsError<'model>>;
    pub fn target(&self) -> &LlamaContext<'model>;
    pub fn target_mut(&mut self) -> &mut LlamaContext<'model>;
    pub fn draft(&self) -> &LlamaContext<'model>;
    pub fn draft_mut(&mut self) -> &mut LlamaContext<'model>;
}
// no Drop impl: declaration order frees the draft first, and keeps destructuring possible (D2)
```

- `LinkedContextsError { target: LlamaContext<'model>, source: LlamaContextLoadError }` gives the target back when the draft cannot be created.
- `LinkedContexts` is `Send` (each field is), and is not `Sync`. That gives no concurrent access, because the accessors only hand out a `&mut` to one context at a time while borrowing the whole pair.
  - There is deliberately no `both_mut()`. A `(&mut, &mut)` pair could be moved into two scoped threads.
  - `target()` and `draft()` return shared references. The read-only `LlamaContext` methods are safe to call together: they do not compute.
- `LlamaModel::new_context_with_ctx_other` is removed. The raw creation logic moves into a `pub(crate)` helper that only `LinkedContexts::new` calls.
- We rely on Rust's declaration-order drop instead of `ManuallyDrop`. This cannot be checked at compile time, so a comment on the fields plus a model-backed test that drops the pair covers it.
- Alternatives considered:
  - Keep the function as `unsafe fn` with documented rules. Rejected: breaking changes are welcome, and an owner type removes the footgun entirely.
  - A lifetime-tied draft `LlamaContext<'target>` that borrows the target. Rejected: calling `decode` on the draft needs `&mut draft` while the target stays borrowed, so the target could not be decoded until the draft is dropped. That blocks the target/draft alternation that speculative decoding needs.
  - Setting `LLAMA_SHARE_COMPUTE_BUFFERS=0` from the crate. Rejected: it is process-global, it loses the memory savings, and it does not fix the drop-order abort.

### D2. `MtpSpeculative` stores its contexts draft-first and gains `from_linked`
- Reorder the fields to `raw, draft_context, target_context`. `Drop` already frees `raw` first, then the fields drop in order.
- `MtpSpeculative::new(target, draft, params)` stays for an independent draft created with `new_context`.
- `MtpSpeculative::from_linked(LinkedContexts, params)` takes the pair apart with `pub(crate) fn into_parts(self) -> (draft, target)`, a plain destructure. This works because `LinkedContexts` has no `Drop` impl.
  - If `llama_rs_mtp_speculative_init` fails, `from_linked` drops the draft before the target: the locals are dropped explicitly in that order, not left to reverse declaration order.
  - Alternative considered: a `Drop` impl plus `ManuallyDrop`/`ptr::read` in `into_parts`. Rejected as needless `unsafe`.
- The accessors (`target_context_mut`, `draft_context_mut`) are unchanged.

### D3. Detokenize overflow
- Factor the size handling in `detokenize_into` into `fn required_len(result: i32) -> usize`, which:
  - panics with `"output string would've been larger than 2GB"` on `i32::MIN`;
  - returns `result.unsigned_abs() as usize` for other negative values.
- Unit-test it directly, because the real overflow needs more than 2 GB of output.
- Alternative considered: return `Result`. Rejected for now: `detokenize` returns `Vec<u8>`, and `token_to_piece` already panics in the same case. Consistency matters more than a second breaking signature change.

### D4. New enum variants and `#[non_exhaustive]`
- `LlamaFtype::MostlyPtq1_0 = LLAMA_FTYPE_MOSTLY_PTQ1_0` and `GgmlType::Ptq1_0 = GGML_TYPE_PTQ1_0`. Both enums are already non-exhaustive. Add both values to the "every value" test lists.
- The `0..GGML_TYPE_COUNT` loop test still works with the gap. It now runs 144 iterations and checks that exactly the listed values are named.
- The `target_exclude` sentinel code keeps using `GGML_TYPE_COUNT`. It is a value, not an array size, so the jump to 144 is harmless. Check that no array is sized by `GGML_TYPE_COUNT`.
- Add `MtmdGenAudioType::Reverb`, and mark `MtmdGenAudioType` and `DflashVariant` `#[non_exhaustive]`. Add a `compile_fail` doctest for each, following the existing `non_exhaustive_decode_error` pattern in `lib.rs:253`.

### D5. `MtmdHelperOptions`
```rust
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MtmdHelperOptions { pub audio_resample_sinc: bool }
impl MtmdHelperOptions { pub fn with_audio_resample_sinc(self, on: bool) -> Self }
```
- `to_raw()` starts from `mtmd_helper_init_opt_default()` and overrides only the fields we expose. Video parameters keep their defaults, so the video fields need no Rust mirror.
- `from_file` and `from_buffer` delegate to `*_with_options(.., MtmdHelperOptions::default())`.
- The struct is `#[non_exhaustive]`, so it is built through `Default` plus `with_*` methods. Later fields are then additive.

### D6. Build script
- **Wuffs:** for `mtmd` with static linking, glob `build/vendor/wuffs/**` the same way as hash, assert exactly one archive, and link it statically. Generalise the existing block into a loop over `["hash", "wuffs"]`, keeping the current assertion message per library.
- **Vulkan:**
  - Remove the `glslc` lookup, `Vulkan_GLSLC_EXECUTABLE`, `SPIRV-Headers_DIR` and the `SPIRV_HEADERS_INCLUDE_DIR` include flags from the Android branch. Keep `VULKAN_INCLUDE_DIR`, because ggml-vulkan still includes `vulkan.hpp`, and the NDK loader path.
  - For all targets, forward `GGML_VULKAN_SHADERC_SOURCE_DIR` when set, with `cargo:rerun-if-env-changed`.
  - If the static `libggml-vulkan-shaderc-combined` archive shows up among the `lib*` libraries, the existing glob links it. Otherwise add an explicit link for it. Decide this by inspecting a real static Vulkan build, not by guessing.
  - Update the Android comment block to describe the new requirements.
- **Packaging:** `/llama.cpp/vendor` and `/llama.cpp/ggml` are already included, so `vendor/wuffs` and `ggml-vulkan/cmake/shaderc` are packaged. Check with `cargo package --list` that the crate stays under the 10 MB limit.

### D7. Tests
Tests follow the existing `test_env` conventions: model-backed tests are `#[ignore]` and read `LLAMA_TEST_*`. New model-backed tests:
- `LinkedContexts` on `LLAMA_TEST_MODEL`, linking two contexts of the same model:
  - create, decode on the target, decode on the draft, then drop;
  - "Draft creation fails", which forces failure with `with_n_seq_max(LLAMA_MAX_SEQ + 1)` (upstream throws, and `llama_init_from_model` returns null). It checks that `LinkedContextsError.target` still decodes.

  On the same CPU backend upstream makes the draft a scheduler child, so the drop test exercises the abort path.
- `MtpSpeculative::from_linked` on `LLAMA_TEST_MTP_MODEL`.
- `n_layer_swa` on `LLAMA_TEST_MODEL`.
- PNM `from_buffer` and the sinc options on `LLAMA_TEST_VISION_MODEL` + `LLAMA_TEST_MMPROJ`. The sinc scenario needs an audio projector. If none is configured, add an optional `LLAMA_TEST_AUDIO_MODEL` + `LLAMA_TEST_AUDIO_MMPROJ` pair to `test_env`, documented like the others.

## Risks / Trade-offs

- [Upstream may refuse to make the draft a child (different backends, MoE cache, pipeline parallelism)] → the drop-order guarantee is still correct, and the drop test just doesn't exercise the abort. Log the upstream "not sharing" message at debug level and accept that.
- [The `vendor-wuffs` archive path or name differs on MSVC (`Release/vendor-wuffs.lib`)] → the `**` glob already copes with this for hash, and the same helper is reused.
- [Vulkan builds now download about 50 MB of sources at build time and fail offline] → document `GGML_VULKAN_SHADERC_SOURCE_DIR` in the sys crate README and in the feature comment in `Cargo.toml`.
- [Users relied on `new_context_with_ctx_other` for non-MTP workflows, such as DFlash drafts with their own decode loop] → `LinkedContexts` covers that through `draft_mut()`/`target_mut()`. The release notes give the migration.
- [Making the enums `#[non_exhaustive]` breaks exhaustive matches downstream] → accepted (breaking changes are welcome), and listed in the release notes.
- [The `update-llama-cpp-v1-1-0` change is not archived yet, and this change's MODIFIED requirements refer to its specs] → archive it first (its remaining tasks 7.3 and 7.4 are verification only). This change's tasks include a check for that.

## Migration Plan

- Three commits, each building and passing `cargo test` on its own:
  1. Submodule, bindings and build script (Wuffs, Vulkan). This includes the minimal source edits needed to compile: the new enum match arms, and the reordered `MtpSpeculative` fields.
  2. Soundness fixes: `LinkedContexts`, removing `new_context_with_ctx_other`, `MtpSpeculative::from_linked`, and the detokenize overflow.
  3. New API: `n_layer_swa`, PTQ1_0, Reverb + `#[non_exhaustive]`, `MtmdHelperOptions`, and docs.
- Rollback: revert the commits. There is no persisted data or format change.
- The release notes list:
  - the removal of `new_context_with_ctx_other` (migrate to `LinkedContexts`);
  - `#[non_exhaustive]` on `MtmdGenAudioType` and `DflashVariant`;
  - the detokenize panic;
  - the Vulkan build-time network requirement and `GGML_VULKAN_SHADERC_SOURCE_DIR`.

## Open Questions

- Does a static Vulkan build pick up `libggml-vulkan-shaderc-combined` through the existing `lib*` glob, or does it need an explicit link line? This is answered during task 1.4. Either answer fits D6.
