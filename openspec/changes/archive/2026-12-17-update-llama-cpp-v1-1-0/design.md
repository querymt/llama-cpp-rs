# Design

## Context

See `proposal.md` for the motivation. The facts below shape the approach. All of them were observed in the v1.1.0 sources or in this repository.

- **Submodule state.** The superproject records v0.9.0 (`cd959ba`). The working submodule checkout is at an older commit (`e79e4bf`), so it shows as modified. Bindings are produced by `generate-bindings`, following `CONTRIBUTING.md`.
- **Removed C APIs and fields.** Calls to removed functions appear in `model.rs` (load, free, new-context, `n_ctx_train`, `n_embd`), in `context/session.rs` (session files and `*_state_data`), and in `context/params/get_set.rs` (`defrag_thold`).
- **`common_fit_params`.** It now takes `const std::vector<std::string> & paths_model`. `wrapper_common.cpp:138` passes a `const char *`. Because `common` is a default feature, the sys crate does not build against v1.1.0 until this call is fixed.
- **The new batch object needs a context.** `llama_batch_ext_init(ctx)` is the only way to create one:
  - Capacity is fixed to `llama_n_batch(ctx)`, and sequence ids are checked against `llama_n_seq_max(ctx)`.
  - Every token needs an explicit position set with `llama_batch_ext_set_pos(idx, llama_pos[4])`. Token entries read only `pos[0]`.
  - Return codes: `add_token` gives -1 when full, -2 for an invalid token id (outside `[0, n_vocab)`), -3 for an invalid sequence id. `add_seq`, `set_pos` and `set_output_logits` return `bool`.
  - `llama_process(ctx, DECODE|ENCODE, batch)` returns the same codes as `llama_decode`. Upstream uses -1 both for an empty batch and for other invalid batches, so the code alone does not say why a batch was refused.
- **Upstream compatibility shim.** Upstream's deprecated `llama_decode(llama_batch)` is now a shim (`llama_batch_compat`). On every call it allocates a fresh `llama_batch_ext` and fills implicit positions from `llama_memory_seq_pos_max(mem, s) + 1`. That function returns -1 when `mem` is null. Positions are recomputed on every call and never written back to the caller's batch.
- **Current `LlamaBatch::add`.** It checks only capacity. It accepts an empty `seq_ids` (writing `n_seq_id = 0`), and it writes past the per-token sequence array when `seq_ids.len() > n_seq_max` (`llama_batch.rs:79`).
- **MTP wrapper.** `llama_rs_mtp_speculative_process` takes a `const llama_batch *` and copies it into a `common_batch`. `llama_rs_mtp_batch_compatible` (`wrapper_common.cpp:166`) rejects batches with no `pos` array, so `get_one` batches are already refused today. `common_speculative_process` itself still takes `common_batch` and has not changed.
- **Quantization parameters.** Each list in `llama_model_quantize_params` uses its own sentinel convention, taken from `src/llama-quant.cpp`:

  | Field | Sentinel |
  |---|---|
  | `imatrix`, `activations`, `statistics` | `name == nullptr` |
  | `stats_schema` | `nullptr` |
  | `kv_overrides` | `key[0] == 0` |
  | `tt_overrides` | `pattern == nullptr` |
  | `prune_layers` | `-1` |
  | `target_exclude` | `GGML_TYPE_COUNT` |

  - `state_file`: `nullptr` disables checkpointing. A non-null empty string enables it with upstream's default file name. A non-empty string is the checkpoint path.
  - `llama_model_quantize` catches exceptions and returns 1.
  - The abort callback can be called from more than one thread: one phase serializes calls with a mutex, and the main tensor loop calls it directly.
- **Resampler passthrough.** When `rate_in == rate_out`, `mtmd_helper_resampler_process` sets `*out = in`. The output then points into the caller's input buffer, not into resampler-owned memory. With empty input it can return 0 samples, with `*out` pointing at an empty buffer.
- **mtmd gen-audio edge cases.** `mtmd_gen_audio_get_info` reports `model_variant = ""` when there is no gen-audio model, but the header allows `nullptr` too. `mtmd_gen_audio_g2p` returns 0 for both "no letter-to-sound model" and "no pronunciation", and -1 when the buffer is too small.
- **CI.** `.github/workflows/llama-cpp-rs-check.yml` runs `cargo clippy -vv`, `cargo fmt --check`, build and test with `--features sampler,mtmd,llguidance`, `cargo publish --workspace --dry-run`, a wasm build, and `generate-bindings` followed by `git diff --exit-code` on three OSes.

## Goals / Non-Goals

**Goals:**
- Zero calls to removed or deprecated llama.cpp entry points from `llama-cpp-2` and `wrapper_common.cpp`.
- The public `LlamaBatch`, `decode`/`encode`, session/state and `MtpSpeculative` signatures stay the same. Only the documented breaking changes are allowed.
- New wrappers own all memory they hand to C, and avoid self-referential structs.
- Every commit in the PR builds.

**Non-Goals:**
- Exposing embedding inputs, M-RoPE multi-positions, state rows or NextN on `LlamaBatch`. The extended API supports these, but they are left for a later change.
- Upstreaming any changes to llama.cpp.
- Changing the CMake feature matrix in `build.rs`, beyond what v1.1.0 forces.
- Crate version bumps.

## Decisions

### D1. `LlamaBatch` becomes a Rust-owned, context-free buffer

`LlamaBatch` stores:
- `tokens: Vec<llama_token>`
- `pos: Vec<llama_pos>`, left empty for `get_one` batches
- `seq_ids: Vec<llama_seq_id>`, the sequence ids of all tokens in one flat vector
- `n_seq_ids: Vec<u32>`, how many entries of `seq_ids` belong to each token, in order
- `outputs: Vec<bool>`
- `allocated: usize`
- `implicit_pos: bool`
- `PhantomData<&'a [LlamaToken]>`

Rules:
- **No per-token allocation.** `new(n_tokens, n_seq_max)` reserves `n_tokens` entries in each vector, so `add` and `clear` don't allocate when tokens have a single sequence. Tokens with more sequences only grow the flat vector.
- **`n_seq_max`** is accepted for compatibility and has no effect. A token with more sequence ids than `n_seq_max` is stored correctly, which removes the current out-of-bounds write. Ids are checked against the context's `n_seq_max` at submit.
- **`add` validation is unchanged.** Only capacity is checked. An empty `seq_ids` is still accepted and is rejected at submit with `NoSequence`.
- **`get_one`** copies the slice instead of borrowing it, and keeps the `'a` lifetime parameter so the public API does not change. It sets `implicit_pos`, leaves `pos` empty, requests output only for the last token, and puts every token on sequence 0. `implicit_pos` never changes after construction.

The `pub(crate) llama_batch` field and the `unsafe impl Send/Sync` go away. `Send` and `Sync` now come for free.

*Alternatives considered:*
- **Make `LlamaBatch` wrap `llama_batch_ext` directly.** This would force `LlamaBatch::new` to take a context, which is a large break across every example and downstream user.
- **Keep `llama_batch` and call the deprecated API.** You explicitly rejected this.
- **`Vec<Vec<llama_seq_id>>`.** Simpler, but it allocates once per token on every `add` and frees on every `clear`, in the hottest loop.

### D2. Each context caches one native batch and fills it on submit

`LlamaContext` gains `batch_ext: Option<NonNull<llama_batch_ext>>`. It is created lazily on the first `decode` or `encode`. That call already takes `&mut self`, and `LlamaContext` is not `Sync`.

A private `submit(&mut self, batch: &LlamaBatch, kind)` does the following:
1. If the batch has more tokens than `llama_n_batch(ctx)`, return `InvalidBatch(TooManyTokens { n_tokens, n_batch })` without touching the native batch.
2. `llama_batch_ext_clear`.
3. If `implicit_pos` is set, compute `next = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1`, which gives 0 when there is no memory, and use `next + i` for token `i`. This is recomputed on every submit and never stored, matching upstream's shim.
4. For each token `i`:
   - If it has no sequence ids, return `NoSequence { index: i }`.
   - `add_token(first_seq_id, id)`. -2 becomes `InvalidToken { index }`, -3 becomes `InvalidSeqId { index, seq_id }`, and any other negative value becomes `Rejected { index }`.
   - `add_seq` for each further sequence id. `false` becomes `InvalidSeqId { index, seq_id }`.
   - `set_pos(&[p, 0, 0, 0])` and `set_output_logits(outputs[i])`. `false` becomes `Rejected { index }`.
5. Call `llama_process`, then map the result through the existing `From<NonZeroI32>`.

Notes:
- **The batch is never modified.** The public `decode(&mut self, batch: &mut LlamaBatch)` and `encode` keep `&mut LlamaBatch` so their signatures don't change.
- **Memory is untouched on rejection.** Every `InvalidBatch` comes back before `llama_process` runs, so the context's memory does not change.
- **Drop order.** `Drop for LlamaContext` frees `batch_ext` before `llama_free`, because the batch holds the context's memory pointer.
- **Test counter.** A `#[cfg(test)]` counter records native batch creations, so a test can check that one context creates exactly one.

*Alternative considered:* allocate and free a `llama_batch_ext` on every call, as upstream's compatibility shim does. That is simpler, but it allocates on every decode in generation loops.

### D3. Typed `InvalidBatch` reason, non-exhaustive error enums

```rust
#[non_exhaustive]
pub enum InvalidBatchReason {
    TooManyTokens { n_tokens: usize, n_batch: u32 },
    InvalidToken { index: usize },
    InvalidSeqId { index: usize, seq_id: llama_seq_id },
    NoSequence { index: usize },
    Rejected { index: usize },
}
```

- `DecodeError` and `EncodeError` both gain `InvalidBatch(InvalidBatchReason)`, and both become `#[non_exhaustive]`.
- The existing `NTokensZero` (-1), `NoKvCacheSlot` (1) and `Unknown(code)` still map results from `llama_process`. `InvalidBatch` comes only from Rust-side and fill-time checks, where the exact cause is known.
- A raw `i32` was rejected because fill codes (-1/-2/-3) overlap with `llama_process` codes (`NTokensZero` is -1), and because `set_pos`/`set_output_logits` failures have no code.

### D4. MTP wrapper takes plain arrays

The new C signature is `llama_rs_mtp_speculative_process(spec, const llama_token*, const llama_pos*, const bool* output, size_t n)`.

The Rust side checks, before the FFI call, that:
- the batch is non-empty,
- every token's sequence list is exactly `[0]`, and
- the batch has explicit positions (`implicit_pos` is false).

These are the same rules `llama_rs_mtp_batch_compatible` enforces today, so `get_one` batches stay rejected. Any failure returns `Status(INVALID_ARGUMENT)` and leaves the drafter unchanged. The C side keeps the null and size checks, and drops `llama_rs_mtp_batch_compatible`.

The C signature change and the `speculative.rs` change land in the same commit, so every commit builds.

### D5. Fit params

The wrapper passes `std::vector<std::string>{path_model}` and wraps the call in `try`/`catch(...)`, returning `COMMON_PARAMS_FIT_STATUS_ERROR` (2) on exception. The Rust API does not change. This is part of the first commit, because the sys crate does not build with `common` without it.

### D6. Removed-API replacements

| Removed | Replacement |
|---|---|
| `llama_load_model_from_file` | `llama_model_load_from_file` |
| `llama_new_context_with_model` | `llama_init_from_model` |
| `llama_free_model` | `llama_model_free` |
| `llama_n_ctx_train` / `llama_n_embd` | `llama_model_n_ctx_train` / `llama_model_n_embd` |
| `llama_save_session_file` / `llama_load_session_file` | `LlamaContext::state_save_file` / `state_load_file` (`session.rs:249`, `:293`) |
| `llama_get_state_size` | `llama_state_get_size` |

- **Session files.** `save_session_file` and `load_session_file` delegate to the existing safe `state_save_file` and `state_load_file`, mapping errors into their own error types, so both paths share one implementation.
- **`copy_state_data(dest)`** calls `llama_state_get_data(ctx, dest, usize::MAX)`, as `state_seq_get_data_ext` already does (`session.rs:524`). Its `unsafe` contract already requires a buffer of at least `get_state_size()` bytes. Asking for the size again inside the call would serialize the whole state twice per copy.
- **`set_state_data(src)`** calls `llama_state_set_data(ctx, src.as_ptr(), src.len())`, which returns 0 on a truncated buffer.

`defrag_thold` is removed with no deprecated shim, as you chose.

### D7. DFlash

`DflashVariant` has variants `None`, `Dflash`, `Dflash2`, `Dspark`, `Lilicorr` and `Unknown(i32)`, with conversions from the raw value. `LlamaModel::dflash_variant()` and `dflash_selector_top_k()` are thin calls.

### D8. Quantization module (`llama-cpp-2/src/quantize.rs`)

- **Ownership.**
  - `QuantizeParams` holds plain Rust data: `CString`s, `Vec<f32>`s and `Vec`s of enums.
  - The raw `llama_model_quantize_params` is built inside `model_quantize`, from a private `RawQuantizeParams<'p>` that borrows `&'p QuantizeParams`.
  - All pointer arrays, with the sentinels listed in Context, live in `RawQuantizeParams` for the duration of the call.
  - The struct is never self-referential, and the builder stays `Clone` (except for the callback, which is held in an `Arc`).
- **Tensor types.**
  - `GgmlType` is its own `#[non_exhaustive]` enum, with one variant for every `ggml_type` in the v1.1.0 `ggml.h` (excluding `GGML_TYPE_COUNT`) plus `Unknown(raw)`. Conversions go both ways.
  - `KvCacheType` is unchanged. Mixing the two would make `KvCacheType` list types no KV cache supports.
- **KV overrides.**
  - These reuse `ParamOverrideValue`.
  - Keys of 128 bytes or more are rejected with `QuantizeError::KeyTooLong`, because the C field is `char[128]`.
  - String values follow the same rule as `LlamaModelParams`.
- **State file.**
  - `QuantizeStateFile::{DefaultName, Path(PathBuf)}`.
  - `with_state_file(QuantizeStateFile) -> Result<Self, QuantizeError>` rejects paths containing NUL, and `without_state_file()` disables checkpointing (the default).
  - In the raw params, `DefaultName` becomes `""`, `Path` becomes the path, and "disabled" becomes `nullptr`.
- **Abort callback.**
  - Stored as `Arc<Mutex<Box<dyn FnMut() -> bool + Send>>>`.
  - An `extern "C"` trampoline locks the mutex and runs the closure under `catch_unwind`. A panic or a poisoned lock counts as an abort.
  - The closure is never called concurrently, and only `Send` is required.
- **Errors.** `QuantizeError` has `NulError`, `KeyTooLong`, `InvalidValue` and `Failed`. A non-zero return from `llama_model_quantize` becomes `Failed`.
- **Optional targets.** `target_bpw` and `target_size` are `Option`s. `None` maps to -1.
- **`LlamaFtype`.** It mirrors every `LLAMA_FTYPE_*` value, plus `Unknown(u32)`. `name()` wraps `llama_ftype_name`.

*Alternative considered:* a self-referential params struct that keeps the raw struct alive. Rejected because it is unsound under moves and needs `Pin`.

### D9. mtmd standalone helpers

- **`MtmdResampler::process<'s>(&'s mut self, input: &'s [f32]) -> Result<&'s [f32], MtmdResampleError>`.**
  - One lifetime ties the output to both the resampler borrow and the input. This is needed because the passthrough mode returns the input pointer.
  - A negative return is an error. A return of 0, or a null output pointer, gives an empty slice, and no slice is ever built from a null pointer.
  - The type is `Send` and not `Sync`.
- **`mtmd_media_meta(buf: &[u8]) -> Result<MtmdMediaMeta, MtmdMediaMetaError>`.** Uses `mtmd_helper_init_opt_default()`. Upstream's -1 for "unknown" becomes `None` for duration and n_frames, and a return of 1 becomes `UnrecognizedFormat`.
- **`gen_audio_info`.** `model_variant` is `Some` only when the pointer is non-null and the string is non-empty. Unmapped types become `MtmdGenAudioType::Unknown`.
- **`gen_audio_g2p`.**
  - Starts with a 256-byte buffer and doubles it while the call returns -1, up to 1 MiB, beyond which it returns `Err(BufferTooLarge)`.
  - The growth loop is a private helper that takes the FFI call as a closure, so it can be unit-tested without a model.
  - A return of 0 becomes `Ok(None)`.
  - Upstream returns 0 both for "no model" and "no pronunciation", so these cannot be told apart. This is documented on the method.
- **`gen_audio_voice(name)`.** Wraps the returned pointer in an owned `MtmdBitmap`. A null pointer becomes `NotFound`.
- **`gen_audio_voice_name(idx)`.** Copies the returned string, which is owned by the model.
- **Documentation.** Gen-audio items are marked experimental in their doc comments, because upstream marks the gen-audio API that way.

### D10. Model-backed tests

- **Running.** Tests that need a model are `#[ignore]` and read their model path from an environment variable. They panic with a message naming the variable when it is unset.
- **Helper.** A `#[cfg(test)]` helper module in `llama-cpp-2` resolves the variables:

  | Variable | Model |
  |---|---|
  | `LLAMA_TEST_MODEL` | a small generative chat GGUF |
  | `LLAMA_TEST_EMBED_MODEL` | an encoder embedding GGUF (BERT-style) |
  | `LLAMA_TEST_MTP_MODEL` | a GGUF with an MTP head |
  | `LLAMA_TEST_VISION_MODEL` + `LLAMA_TEST_MMPROJ` | a vision model and its vision-only mmproj |

## Risks / Trade-offs

- **Per-token FFI cost.** Filling the batch costs about 4 FFI calls per token. Prompt prefill of thousands of tokens adds microseconds next to the milliseconds a decode takes. *Mitigation:* this matches what upstream's compatibility shim does internally, so there is no regression versus the deprecated path.
- **Different error for oversized batches.** A batch larger than `n_batch` now fails with `InvalidBatch(TooManyTokens { .. })` before submission, which some callers may have matched differently. *Mitigation:* documented in the release notes. The batch failed before this change too, only with a different code.
- **Implicit positions follow the cache.** Positions for `get_one` are resolved at each submit from memory. If the caller edits the KV cache between two submissions of the same batch, the second submission uses the new end of sequence 0. This matches upstream's shim, which also recomputes on every call.
- **`get_one` batches still cannot feed MTP.** Callers who want MTP keep using batches with explicit positions, as today.
- **Build-system drift.** v1.1.0 no longer has a `LLAMA_CURL` option. It adds `LLAMA_BUILD_UI`, `LLAMA_CONNECT` and `LLAMA_SUBPROCESS`, and `LLAMA_SUBPROCESS` defaults to ON on some platforms. *Mitigation:* `build.rs` drops `LLAMA_CURL` and forces the three new options OFF explicitly, then checks that `common` and `mtmd` are still produced with the expected library names.
- **Bindgen output.** Bindgen may choke on the new function-pointer struct `mtmd_helper_video_decoder`, or on the `DEPRECATED` macro around `llama_batch`. *Mitigation:* regenerate bindings first, and adjust the `generate-bindings` allow/block lists only if needed. CI's "regenerate and diff" check guards against drift on all three OSes.
- **Thin test coverage of new paths.** Tests that need a real model (decode, quantize, mtmd voices) cannot run in plain CI. *Mitigation:* pure-Rust unit tests cover builders, conversions, sentinels, error mapping and the g2p growth loop. Model-backed scenarios run as `#[ignore]` tests against the models named in D10.
- **Breaking changes in a 0.1.x release.** Cargo treats 0.1.x versions as compatible, so downstream crates on `^0.1` pick up the breaking changes on `cargo update`. *Mitigation:* `#[non_exhaustive]` limits future breakage, and the release notes list every break. A version bump is out of scope.

## Migration Plan

1. Land everything as a single PR with three commits, each of which builds and passes `cargo test`:
   1. **Submodule, bindings, build and removed APIs:** submodule pointer, regenerated bindings, `build.rs` options, the fit-params wrapper fix, removed-API replacements, and the `defrag_thold` removal. `LlamaBatch` and the MTP wrapper still use the deprecated (but present) batch API.
   2. **Batch migration:** `LlamaBatch`, `InvalidBatchReason`, `submit`, the MTP wrapper's C signature together with `speculative.rs`, and the examples.
   3. **New APIs:** DFlash, quantize and the mtmd helpers.
2. Rollback means reverting the PR. The submodule pointer and the bindings revert together.
3. Downstream users must:
   - delete calls to `with_defrag_thold` and `defrag_thold`;
   - add a wildcard arm wherever they match `DecodeError` or `EncodeError`.

## Open Questions

None.
