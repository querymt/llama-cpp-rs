# Tasks

Model-backed tests are `#[ignore]` and take their models from the environment variables in design D10: `LLAMA_TEST_MODEL`, `LLAMA_TEST_EMBED_MODEL`, `LLAMA_TEST_MTP_MODEL`, `LLAMA_TEST_VISION_MODEL` and `LLAMA_TEST_MMPROJ`. Groups 1–2 form commit 1, group 3 forms commit 2, and groups 4–6 form commit 3. Each commit must build and pass `cargo test` on its own.

## 1. Vendored release, build and bindings (commit 1)

- [x] 1.1 In `llama-cpp-sys-2/llama.cpp`, run `git fetch --tags origin && git checkout v1.1.0`, then `git add llama-cpp-sys-2/llama.cpp`. Verify that `git diff --cached --submodule` shows `171527522610996f5f0acf12334e185156ca8f44` and that `git submodule status` shows no `+` prefix ("Submodule pointer matches the release tag").
- [x] 1.2 In `wrapper_common.cpp`, make `llama_rs_fit_params` pass `std::vector<std::string>{path_model}` to `common_fit_params`, inside `try`/`catch(...)` that returns 2 (design D5). Leave the C signature in `wrapper_common.h` and the MTP wrapper unchanged. This must happen before any build, because `common` is a default feature.
- [x] 1.3 Update the CMake defines in `llama-cpp-sys-2/build.rs` against v1.1.0 `CMakeLists.txt`:
  - remove the obsolete `LLAMA_CURL` define;
  - set `LLAMA_SUBPROCESS`, `LLAMA_BUILD_UI` and `LLAMA_CONNECT` to `OFF` explicitly, because `LLAMA_SUBPROCESS` defaults to ON on some platforms;
  - confirm the `llama-common`, `llama-common-base`, `mtmd` and `vendor/hash` libraries that `build.rs` links still exist at the expected paths.

  Verify that `cargo build -p llama-cpp-sys-2`, `cargo build -p llama-cpp-sys-2 --features mtmd` and `cargo build -p llama-cpp-sys-2 --no-default-features` all succeed, and that the CMake configure log shows the three options OFF ("Optional components disabled").
- [x] 1.4 Regenerate bindings with `cargo run --bin generate-bindings`. Adjust the allow/block lists only if bindgen fails on `mtmd_helper_video_decoder` or on the `DEPRECATED` macros. Verify:
  - `rg` over `llama-cpp-sys-2/src/` finds none of `llama_load_model_from_file|llama_new_context_with_model|llama_free_model|llama_get_state_size|defrag_thold` ("Removed symbols are absent from bindings");
  - it does find `llama_batch_ext_init`, `llama_process`, `llama_model_dflash_variant` and `mtmd_helper_resampler_init` ("New symbols are present in bindings");
  - running the generator a second time leaves `git diff --exit-code llama-cpp-sys-2/src` clean ("Regenerating bindings produces no diff").

## 2. Removed upstream APIs in `llama-cpp-2` (commit 1)

- [x] 2.1 Add a `#[cfg(test)]` helper module that resolves the D10 environment variables and panics with a message naming the variable when it is unset. Verify with `cargo test -p llama-cpp-2 --no-run`.
- [x] 2.2 In `model.rs`, make these replacements:
  - `llama_load_model_from_file` → `llama_model_load_from_file`
  - all three `llama_new_context_with_model` → `llama_init_from_model`
  - `llama_free_model` → `llama_model_free`
  - `llama_n_ctx_train` → `llama_model_n_ctx_train`
  - `llama_n_embd` → `llama_model_n_embd`

  Add `#[ignore]` tests on `LLAMA_TEST_MODEL` for "Load, create context, drop", "Model dimension queries unchanged" (compare with the GGUF metadata `*.context_length` and `*.embedding_length`) and "Fit params with one model path". Verify with `cargo check -p llama-cpp-2` and the ignored tests.
- [x] 2.3 In `context/session.rs` (design D6):
  - make `save_session_file` and `load_session_file` delegate to `state_save_file` and `state_load_file`;
  - make `get_state_size` call `llama_state_get_size`;
  - make `copy_state_data` call `llama_state_get_data(ctx, dest, usize::MAX)`;
  - make `set_state_data` call `llama_state_set_data(ctx, src.as_ptr(), src.len())`;
  - update the doc comments: `set_state_data` returns 0 on failure.

  Add `#[ignore]` tests on `LLAMA_TEST_MODEL` for "Round-trip through session file", "Interchangeable with state_*_file", "Size bounds copied bytes", "In-memory round trip" and "Truncated buffer does not overread". Verify with `cargo test -p llama-cpp-2 -- --ignored session`.
- [x] 2.4 Remove `with_defrag_thold` and `defrag_thold` from `context/params/get_set.rs`, together with their doctests, and add a `compile_fail` doctest that calls `with_defrag_thold` ("Removed accessor fails to compile"). Add a unit test that compares every field of `LlamaContextParams::default()` with `llama_context_default_params()`, including `moe_cache_cpu_share` ("Unwrapped field keeps upstream default"). Verify that `rg defrag_thold llama-cpp-2 examples` finds only the `compile_fail` doctest and that `cargo test -p llama-cpp-2` passes.
- [x] 2.5 Commit-1 checkpoint: verify that `cargo build --workspace`, `cargo build --features sampler,mtmd,llguidance` and `cargo test -p llama-cpp-2` pass. `LlamaBatch` and the MTP wrapper still use the deprecated batch API at this point. Commit as "Update llama.cpp to v1.1.0: submodule, bindings and removed APIs".

## 3. Batch migration to the extended batch API (commit 2)

- [x] 3.1 Rewrite `llama_batch.rs` as a Rust-owned buffer (design D1):
  - the buffer holds `tokens`, `pos`, flat `seq_ids` with per-token `n_seq_ids`, `outputs`, `allocated` and `implicit_pos`;
  - `new` reserves capacity up front, and `n_seq_max` is ignored;
  - `add` checks only capacity and still accepts an empty `seq_ids`;
  - `get_one` copies its input, puts every token on sequence 0, sets `implicit_pos`, and sets output only on the last token;
  - remove the `unsafe impl Send/Sync` and the `llama_batch_free` drop;
  - keep the public signatures, and add the `pub(crate)` accessors that `context.rs` and `speculative.rs` need.

  Add unit tests for:
  - "Adding past capacity fails", "Empty get_one rejected", "Clear resets count", "More sequence ids than n_seq_max" (the add half) and "Batch dropped without a backend";
  - a test that fill, `clear` and refill with single-sequence tokens leave every internal `Vec::capacity()` unchanged;
  - `static_assertions` that `LlamaBatch` is `Send + Sync`.

  Verify with `cargo test -p llama-cpp-2 llama_batch`.
- [x] 3.2 In `lib.rs` (design D3):
  - add `InvalidBatchReason`;
  - add `InvalidBatch(InvalidBatchReason)` to `DecodeError` and `EncodeError`;
  - mark all three enums `#[non_exhaustive]`, with doc comments for each reason.

  Add unit tests for the `Display` text of each reason, and a `compile_fail` doctest for "Exhaustive match needs a wildcard". Verify with `cargo test -p llama-cpp-2`.
- [x] 3.3 Add a lazily created native batch to `LlamaContext` (`Option<NonNull<llama_batch_ext>>`), plus a `#[cfg(test)]` creation counter. Free the batch in `Drop` before `llama_free`. Do the same in any other context-owning type that drops a raw context, such as the contexts in `MtpSpeculative`. Add an `#[ignore]` test on `LLAMA_TEST_MODEL` that decodes 10,000 single-token batches on one context, checks that the counter rose by exactly 1, and drops the context ("Long generation loop"). Check the drop order by code review.
- [x] 3.4 Implement the private `submit(&mut self, &LlamaBatch, kind)` and rewrite `LlamaContext::decode` and `encode` on top of `llama_process` (design D2):
  - check `n_tokens` against `llama_n_batch` before filling;
  - resolve implicit positions from `llama_memory_seq_pos_max(mem, 0) + 1` on every submit (0 when there is no memory), without writing them to the batch;
  - map fill failures to the `InvalidBatchReason` variants;
  - document on `decode` and `encode` that the batch is not modified and that `get_one` positions follow the current memory.

  Add `#[ignore]` tests:
  - on `LLAMA_TEST_MODEL`: "Multi-sequence token decoded", "More sequence ids than n_seq_max" (the decode half), "Output flag controls logits availability", "Batch unchanged by decode", "Consecutive get_one decodes", "Same get_one batch decoded twice", "Resubmitting after a KV-cache edit", "Empty batch", "Batch larger than context batch size", "Sequence id out of range", "Token id out of vocabulary" and "Token without a sequence". The rejection tests also check that `seq_pos_max(0)` is unchanged.
  - on `LLAMA_TEST_EMBED_MODEL`: "Context without memory" and "Embedding model encode".

  Verify with the ignored tests.
- [x] 3.5 Move the MTP wrapper to plain arrays, changing the C++ and Rust sides together (design D4):
  - change `llama_rs_mtp_speculative_process` in `wrapper_common.{h,cpp}` to `(spec, const llama_token* tokens, const llama_pos* pos, const bool* output, size_t n)`, returning `LLAMA_RS_STATUS_INVALID_ARGUMENT` on null pointers or `n == 0`;
  - remove `llama_rs_mtp_batch_compatible`, and regenerate the wrapper bindings;
  - in `speculative.rs::process`, reject empty batches, any token whose sequence ids are not exactly `[0]`, and `implicit_pos` batches with `Status(-1)`, then pass the token, position and output slices.

  Add tests:
  - unit tests that need no model and go through a test seam over the validation function: "Multi-sequence batch rejected", "Empty batch rejected" and "get_one batch rejected";
  - an `#[ignore]` test on `LLAMA_TEST_MTP_MODEL`: "Prompt batch processed".

  Verify with `cargo test -p llama-cpp-2 speculative`. Also check that the C++ compiler output for `wrapper_common.cpp` in `cargo build -vv` has no `-Wdeprecated-declarations` warnings ("Wrapper compiles with no deprecation warnings").
- [x] 3.6 Build every example (`usage`, `llguidance`, `simple`, `embeddings`, `reranker`, `mtmd`) and fix any breakage caused by the batch, error or params changes. Verify that `cargo build --workspace --examples` and `cargo build -p llama-cpp-2 --example llguidance --features llguidance` both succeed.
- [x] 3.7 Commit-2 checkpoint: verify that `rg 'llama_decode|llama_encode|llama_batch_init|llama_batch_get_one|llama_batch_free|struct llama_batch\b' llama-cpp-2/src llama-cpp-sys-2/wrapper_common.cpp` finds nothing, and that `cargo test -p llama-cpp-2` passes. Commit as "Update llama.cpp to v1.1.0: batch migration".

## 4. DFlash introspection (commit 3)

- [x] 4.1 Add the `DflashVariant` enum to `model.rs` (`None`, `Dflash`, `Dflash2`, `Dspark`, `Lilicorr`, `Unknown(i32)`), with conversion from `llama_dflash_variant`. Add `LlamaModel::dflash_variant()` and `LlamaModel::dflash_selector_top_k()` with doc comments. Unit-test the conversion of each known value and of one unknown value ("Unrecognised upstream value"). Add `#[ignore]` tests on `LLAMA_TEST_MODEL` for "Ordinary model" and "Model without selector head". Verify with `cargo test -p llama-cpp-2 dflash`.

## 5. Model quantization (commit 3)

- [x] 5.1 Create `llama-cpp-2/src/quantize.rs` and export it from `lib.rs`:
  - an `LlamaFtype` enum mirroring every `LLAMA_FTYPE_*` value, plus `Unknown(u32)`, with conversions and `name()` that wraps `llama_ftype_name`;
  - a `#[non_exhaustive]` `GgmlType` enum with one variant for every `ggml_type` in v1.1.0 `ggml.h` except `GGML_TYPE_COUNT`, plus `Unknown(raw)`, with conversions both ways (design D8);
  - `QuantizeError` (`NulError`, `KeyTooLong`, `InvalidValue`, `Failed`).

  Unit-test the ftype round trips, "Name lookup" (`MostlyQ4KM.name()` equals the `llama_ftype_name` string), "Known type round trip" for every value in `0..GGML_TYPE_COUNT` that ggml defines, and "Unrecognised tensor type". Verify with `cargo test -p llama-cpp-2 quantize`.
- [x] 5.2 Implement the `QuantizeParams` builder. Defaults come from `llama_model_quantize_default_params()`. It has setters and getters for every scalar field: `nthread`, `ftype`, output and token-embedding types (as `Option<GgmlType>`), the flags, `max_buf_size`, and `target_bpw`/`target_size` as `Option`. Unit-test "Defaults inspected" and "Setters reflected in getters". Verify with `cargo test -p llama-cpp-2 quantize`.
- [x] 5.3 Add the owned inputs and the raw params builder:
  - the list inputs: imatrix, activations, statistics, stats schema, KV overrides (reject keys of 128 bytes or more), tensor-type overrides, target exclude and prune layers;
  - `QuantizeStateFile::{DefaultName, Path}` with `with_state_file`, which rejects NUL, and `without_state_file`;
  - `RawQuantizeParams<'p>`, which builds sentinel-terminated arrays according to the table in design.md. Empty collections map to null pointers, and the state file maps to null, `""` or the path.

  Unit-test:
  - "Builder outlives source data": build the raw params, drop the source temporaries, and read the arrays back through the raw pointers;
  - "Empty lists passed as absent", "Disabled by default", "Default state file name", "Explicit state file path" and "Path with NUL", all through `RawQuantizeParams`.

  Verify with `cargo test -p llama-cpp-2 quantize`.
- [x] 5.4 Add the abort callback: `Arc<Mutex<Box<dyn FnMut() -> bool + Send>>>` with an `extern "C"` trampoline that uses `catch_unwind`, where a panic or a poisoned lock means abort. Unit-test the trampoline directly for true, false and panic results. Verify with `cargo test -p llama-cpp-2 quantize`.
- [x] 5.5 Implement `model_quantize(input: &Path, output: &Path, params: &QuantizeParams) -> Result<(), QuantizeError>`, with `no_run` rustdoc examples. Add tests:
  - "Missing input file", which runs without a model;
  - `#[ignore]` tests on `LLAMA_TEST_MODEL` for "Successful dry run" (no output file is created), "Abort requested" and "Panicking callback".

  Verify with `cargo test -p llama-cpp-2 quantize` and the ignored tests.

## 6. Multimodal standalone helpers, `mtmd` feature (commit 3)

- [x] 6.1 Add `MtmdBitmap::set_transcript(&mut self, &str) -> Result<(), NulError>`, with docs. Unit-test "NUL in transcript", which needs no model because it only builds a bitmap from audio data. Add an `#[ignore]` test on `LLAMA_TEST_VISION_MODEL` + `LLAMA_TEST_MMPROJ` for "Set transcript" followed by tokenization. Verify with `cargo test -p llama-cpp-2 --features mtmd transcript`.
- [x] 6.2 Add `MtmdResampler`, with `new(rate_in, rate_out)`, `process<'s>(&'s mut self, &'s [f32])` and `Drop`. A 0 return or null pointer gives an empty slice, and a negative return is an error (design D9). It is `Send` and not `Sync`, enforced with `static_assertions`. Unit-test "Invalid rate", "Passthrough", "Downsampling stream" (48 kHz to 16 kHz in ten chunks, total within ±64 samples of 16,000) and "Empty input" in both modes. Add a `compile_fail` doctest for "Output outlives next call". Verify with `cargo test -p llama-cpp-2 --features mtmd resampler`.
- [x] 6.3 Add `mtmd_media_meta(&[u8]) -> Result<MtmdMediaMeta, MtmdMediaMetaError>`, together with the `MtmdMediaType` enum and `Option` duration and frame count. Unit-test "WAV buffer", using a 2 s, 16 kHz mono WAV generated in the test, and "Unrecognised bytes", using 64 bytes of `0xAB`. Verify with `cargo test -p llama-cpp-2 --features mtmd media_meta`.
- [x] 6.4 Add `MtmdGenAudioType`, with 15 variants plus `Unknown`, and `MtmdGenAudioInfo`, where `model_variant` is `None` for a null or empty string. On `MtmdContext`, add `gen_audio_info()`, `gen_audio_voice_name(idx)`, `gen_audio_voice(name)` and `gen_audio_g2p(word)`. `gen_audio_g2p` uses a private growth-loop helper that takes the FFI call as a closure, with buffers from 256 bytes up to a 1 MiB cap. Mark these as experimental in their docs. Add tests:
  - unit tests for the type conversions;
  - unit tests of the growth loop with a fake closure: "Long pronunciation" (the closure returns -1 until the buffer exceeds 4 KiB, then writes a 3 KiB string, which must come back whole), `Ok(None)` on 0, and `BufferTooLarge` when the closure never fits;
  - `#[ignore]` tests on `LLAMA_TEST_VISION_MODEL` + `LLAMA_TEST_MMPROJ` for "Vision-only projector", "Index out of range", "Unknown voice name" and "No letter-to-sound model".

  Verify with `cargo test -p llama-cpp-2 --features mtmd gen_audio`.
- [x] 6.5 Confirm that all new mtmd items sit behind `#[cfg(feature = "mtmd")]` ("Feature disabled"). Verify with `cargo doc -p llama-cpp-2 --no-deps`, without the feature, that none of the new items appear.

## 7. Integration checks

- [x] 7.1 Run the same commands as CI (`.github/workflows/llama-cpp-rs-check.yml`) and make sure all of them pass:
  - `cargo fmt --check`
  - `cargo clippy -vv`
  - `cargo build --features sampler,mtmd,llguidance -vv`
  - `cargo test --features sampler,mtmd,llguidance`
  - `cargo run --bin generate-bindings && git diff --exit-code`
  - `cargo publish --workspace --verbose --dry-run`, run after committing, because it refuses a dirty tree

  Also run `cargo check -p llama-cpp-2 --no-default-features`, which confirms the batch, quantize and DFlash code compile without `common` while fit params and MTP stay behind it. Leave the wasm and CUDA builds to CI.
- [x] 7.2 Run smoke tests with local models:
  - `simple` with `LLAMA_TEST_MODEL`, which should generate coherent text;
  - `embeddings` with `LLAMA_TEST_EMBED_MODEL` and two prompts, which exercises encode with several sequences;
  - `reranker` with a reranker GGUF;
  - `mtmd` with `LLAMA_TEST_VISION_MODEL`, `LLAMA_TEST_MMPROJ` and an image.

  Verify that each completes without errors and gives output comparable to the pre-update build.
- [ ] 7.3 With every D10 variable set, run `cargo test --features mtmd -- --ignored` and verify that all ignored tests pass.
- [ ] 7.4 Run `openspec validate update-llama-cpp-v1-1-0 --strict`. Commit group 4–6 as "Update llama.cpp to v1.1.0: new APIs". In the PR description, list the breaking changes:
  - `defrag_thold` accessors removed;
  - `InvalidBatch` added, and `DecodeError`/`EncodeError` now `#[non_exhaustive]`;
  - shipped as a 0.1.x release, so `^0.1` users pick these up on `cargo update`.

  Verify that validation passes, that `git log` shows the three commits, that `git rebase -x 'cargo build --workspace' HEAD~3` succeeds (every commit builds), and that PR CI is green on a fresh recursive clone ("Fresh clone builds the pinned release").

## Workflow follow-up

- Archive the change once the PR has been merged and reviewed.
