# Tasks

Model-backed tests are `#[ignore]` and read the `LLAMA_TEST_*` variables documented in `llama-cpp-2/src/test_env.rs`. Run them with `--lib -- --ignored --test-threads=1` (see the flake note in `update-llama-cpp-v1-2-0/tasks.md` 7.3). Groups 1–2 form commit 1, groups 3–5 form commit 2, and groups 6–8 form commit 3 (design, Migration Plan). Each commit must build and pass `cargo test` on its own.

## 0. Preconditions

- [x] 0.1 Confirm `update-llama-cpp-v1-2-0` is archived, so that `openspec/specs/model-introspection` exists and `openspec/specs/vendored-llama-cpp` names `v1.2.0`. If it is not archived, finish its open tasks 2.3 and 7.3 (or record them as not run) and archive it first. Verify with `openspec list --specs`, which lists `model-introspection` and `detokenization`.

## 1. Vendored release and bindings (commit 1)

- [x] 1.1 In `llama-cpp-sys-2/llama.cpp`, run `git fetch origin tag b13435 && git checkout b13435`, then `git add llama-cpp-sys-2/llama.cpp`. Verify that `git diff --cached --submodule` shows `0c93da0d76cbbb62489684e048407cfeff73bd31` and that `git submodule status` has no `+` prefix ("Submodule pointer matches the release tag").
- [x] 1.2 Regenerate bindings with `cargo run --bin generate-bindings`. Verify:
  - `rg` over `llama-cpp-sys-2/src/` finds `llama_model_probe_data` and `dkl_probes`;
  - it still finds none of the removed symbols listed in the spec;
  - a second generator run leaves `git diff --exit-code llama-cpp-sys-2/src` clean.
- [x] 1.3 Build without source edits: `cargo build --workspace` and `cargo check -p llama-cpp-2 --features sampler,mtmd,llguidance`. If either fails, make the minimum edit needed and note it in the commit message. Verify that both commands pass and that `cargo package -p llama-cpp-sys-2 --list --allow-dirty` lists `llama.cpp/ggml/src/ggml-cuda/device-pass.h`, `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-codegen.cpp` and `llama.cpp/src/models/aion.cpp`.

## 2. Build script (commit 1)

- [x] 2.1 In the `opencl` block of `llama-cpp-sys-2/build.rs`, forward `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH` to CMake when it is set, with `cargo:rerun-if-env-changed` (design D12). Document the build-time download and the variable in the `opencl` feature comment in `llama-cpp-sys-2/Cargo.toml` and in `llama-cpp-sys-2/README.md`. Verify by reading the diff that the option is passed only when the variable is set ("Variable unset"). If an OpenCL SDK is available, also verify that `cargo build -vv --features opencl` with the variable set to `OFF` shows `-DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF` ("Download turned off"); otherwise record in the PR that it was not run.
- [x] 2.2 Commit-1 checkpoint. Verify that these pass:
  - `cargo build --workspace`
  - `cargo build --features sampler,mtmd,llguidance`
  - `cargo test --features sampler,mtmd,llguidance`
  - `cargo check -p llama-cpp-2 --no-default-features`

  Commit as "Update llama.cpp to b13435: submodule, bindings and build".

## 3. Layer fit and system memory (commit 2)

- [x] 3.1 Add `shares_compute` to `llama_rs_fit_extra` in `wrapper_common.h`, copy it into `common_fit_extra_model` in `llama_rs_fit_params`, and regenerate bindings. Verify that `rg shares_compute llama-cpp-sys-2/src/common.rs` finds the field and that a second generator run is clean.
- [x] 3.2 Rework `FitExtraModel` (design D8): `#[non_exhaustive]`, `new(paths, model_params, context_params)`, `with_shares_model`, `with_shares_compute`; pass the flag in `fit_params`; move the in-tree uses to the constructor. Document when to set the flag (a draft created with `LinkedContexts`). Add:
  - a unit test for the constructor defaults ("Flag defaults to not shared");
  - a `compile_fail` doctest with a struct literal ("Struct literal fails to compile");
  - an `#[ignore]` test on `LLAMA_TEST_MTP_MODEL` that runs `fit_params` with and without the flag and asserts that the fitted `n_ctx` with the flag is not smaller ("Shared compute buffers").

  Verify with `cargo test -p llama-cpp-2 fit_extra`, `cargo test -p llama-cpp-2 --doc FitExtraModel` and the ignored test.
- [x] 3.3 Add `llama_rs_memory_available` to the wrapper (including `"llama.cpp/src/llama-ext.h"`, design D9), regenerate bindings, and add `llama_cpp_2::memory_available() -> Option<u64>` behind `common` with docs that name the cgroup limit. Add a unit test that the value is `Some(n)` with `n > 0` on Linux and macOS ("Value known") and a unit test of the 0 → `None` mapping on a small private helper ("Value unknown"). Verify with `cargo test -p llama-cpp-2 memory_available` and with `cargo check -p llama-cpp-2 --no-default-features`.

## 4. MoE cache fit wrapper (commit 2)

- [x] 4.1 Add to `wrapper_common.h` the plain structs `llama_rs_moe_cache_fit_options` (margins, `fit_after`, `verbose`, the five keep flags, draft kind, draft paths, `paired`, draft `n_gpu_layers` and `n_ubatch`) and `llama_rs_moe_cache_fit_result` (design D3 output), and the function `llama_rs_moe_cache_fit(paths, n_paths, mparams, cparams, options, result)`. Regenerate bindings. Verify that `rg llama_rs_moe_cache_fit llama-cpp-sys-2/src/common.rs` finds it and that a second generator run is clean.
- [x] 4.2 Implement it in `wrapper_common.cpp` (design D2–D4, D6):
  - build `common_params` with the mapping of D3, under a comment that lists the mapping and names `common_model_params_to_llama` / `common_context_params_to_llama` as its source;
  - derive the keep flags as in D4;
  - map the draft as in D6;
  - call `common_moe_cache_fit`, fill the result, catch every exception.

  Verify that `cargo build -p llama-cpp-sys-2` passes with no new warnings from `wrapper_common.cpp`, and that the mapping comment covers every assignment in the two upstream functions at `b13435` (check them side by side and note any field left out on purpose).

## 5. MoE cache fit API (commit 2)

- [x] 5.1 Add `llama-cpp-2/src/model/params/moe_cache_fit.rs` behind `common` with `MoeCacheKeep`, `MoeCacheFitOptions`, `MoeCacheFitDraft`, `MoeCacheFitReport` and `MoeCacheFitError` (design D5, D6), re-exported from `model::params`. Verify with `cargo doc -p llama-cpp-2 --no-deps` (types present) and `cargo check -p llama-cpp-2 --no-default-features` (types absent, build passes).
- [x] 5.2 Implement `LlamaModelParams::fit_moe_cache` (design D5): hold `lock_logger()`, call the wrapper, apply the result through the existing setters and the `add_cpu_moe_override` path, compute `changed`. Add tests that need no model file, using `test_env::backend()`:
  - "Empty path list" returns `MoeCacheFitError::NoPaths` and changes nothing;
  - "Unreadable model file" returns a report with `changed == false`;
  - "Tensor split mode" returns a report with `changed == false`;
  - "Nothing changed": the report's values equal the parameters from before the call.

  Verify with `cargo test -p llama-cpp-2 moe_cache_fit`.
- [x] 5.3 Add `#[ignore]` tests on existing variables:
  - `LLAMA_TEST_MODEL`: "Model without experts" (report unchanged), and "Caller placed the tensors" (an override added before the call is still the only one, in place);
  - `LLAMA_TEST_MTP_MODEL`: the fit with `MoeCacheFitDraft::mtp()` returns a report.

  Verify with `cargo test -p llama-cpp-2 --lib -- --ignored --test-threads=1 moe_cache_fit`.
- [x] 5.4 Add the optional `LLAMA_TEST_MOE_MODEL` (a mixture-of-experts GGUF) to `test_env.rs` and its table, and `#[ignore]` tests on it:
  - "Report matches the parameters";
  - "Non-default ubatch kept" and "Default value marked as kept";
  - "CPU share is never chosen";
  - "MTP context measured" is skipped for a model without an MTP head; "Separate draft model measured" uses `LLAMA_TEST_MODEL` as the draft;
  - "Both fits in order": `fit_moe_cache`, then `fit_params`, then load and create a context;
  - "Model larger than device memory" asserts the override and a cache size above 0 when `report.changed`, and the "Model fits in device memory" outcome otherwise.

  Verify with the ignored-test command above. Record in the PR which outcome the machine gave, the backend, and that the CUDA-only choices (load mode, larger ubatch, in-graph CPU share) were or were not exercised.
- [x] 5.5 Write the docs of `fit_moe_cache` and its types: what each parameter choice is (one table, from `docs/moe-cache.md`), the order `fit_moe_cache` → `fit_params` → load, that it reads the model metadata several times, that reasons for "nothing changed" go to stderr, that a caller's `n_rs_seq` is not measured, and when to set `with_paired`. Update the docs of `with_moe_cache_cpu_share` (in-graph on CUDA with pinned host experts, one device, threads that leave 2 CPUs free) and of `with_moe_cache_size` (point to `fit_moe_cache`). Add a doctest that builds the options and compiles a call (`no_run`). Verify with `cargo test -p llama-cpp-2 --doc moe_cache` and `cargo doc -p llama-cpp-2 --no-deps` with no warnings.
- [x] 5.6 Commit-2 checkpoint. Verify that `cargo test --features sampler,mtmd,llguidance`, `cargo clippy -vv` and `cargo run --bin generate-bindings && git diff --exit-code` pass. Commit as "Update llama.cpp to b13435: MoE cache fit and shared compute buffers".

## 6. Model and context parameters (commit 3)

- [x] 6.1 Add `with_use_extra_bufts` / `use_extra_bufts` and `with_check_tensors` / `check_tensors` to `LlamaModelParams` (design D10), with doctests and both fields in the `Debug` output. Add unit tests for "Default equals upstream" (compare with `llama_model_default_params()`) and "Setter reflected in getter", and an `#[ignore]` test on `LLAMA_TEST_MODEL` for "Valid model loads with validation". Verify with `cargo test -p llama-cpp-2 extra_bufts check_tensors` (two filters, run separately) and the ignored test.
- [x] 6.2 Add `with_n_outputs_max` / `n_outputs_max` and `with_n_outputs_max_per_seq` / `n_outputs_max_per_seq` to `LlamaContextParams`, with doctests that state what 0 means. Add unit tests for "Defaults equal upstream" and "Setters reflected in getters", and an `#[ignore]` test on `LLAMA_TEST_MODEL` for "Context created with limits". Verify with `cargo test -p llama-cpp-2 n_outputs_max` and the ignored test.

## 7. Quantization and queries (commit 3)

- [x] 7.1 Add `DklProbe`, `QuantizeParams::with_dkl_probes` / `dkl_probes()` and the `_dkl_probes` array in `RawQuantizeParams` (design D11). Document that the rows are used only with a target bpw or target size, and where they come from (`llama-imatrix --dkl-probe`). Add unit tests: "Rows passed to the vendored library" (two rows, then a null-name entry), "Empty list passed as absent" (null pointer), "Name with NUL". Add an `#[ignore]` test on `LLAMA_TEST_MODEL` for "Repeated row" (target bpw set, two equal rows, `dry_run`), and assert `QuantizeError::Failed`. Verify with `cargo test -p llama-cpp-2 dkl` and the ignored test.
- [x] 7.2 Add `llama_rs_state_seq_compat_id` to the wrapper, regenerate bindings, and add `LlamaContext::state_seq_compat_id()` in `context/session.rs` behind `common`. The docs state what the id covers and that weights and adapters are not part of it. Add `#[ignore]` tests on `LLAMA_TEST_MODEL`: "Same model and parameters", "Independent of tokens", "Different layout" (`with_n_rs_seq(0)` against `with_n_rs_seq(1)`). Verify with `cargo test -p llama-cpp-2 --lib -- --ignored --test-threads=1 compat_id`.
- [x] 7.3 Add `llama_rs_model_lazy_size` to the wrapper, regenerate bindings, and add `LlamaModel::lazy_size()` in `model.rs` behind `common`, documented next to `size()`. Add `#[ignore]` tests on `LLAMA_TEST_MODEL`: "Model without on-demand tensors" (load with `LlamaLazyMode::Off`) and "Bounded by model size". Verify with `cargo test -p llama-cpp-2 --lib -- --ignored --test-threads=1 lazy_size`.

## 8. Integration checks (commit 3)

- [ ] 8.1 Run the CI commands from `.github/workflows/llama-cpp-rs-check.yml`:
  - `cargo fmt --check`
  - `cargo clippy -vv`
  - `cargo build --features sampler,mtmd,llguidance -vv`
  - `cargo test --features sampler,mtmd,llguidance`
  - `cargo run --bin generate-bindings && git diff --exit-code`
  - `cargo build --workspace --examples`
  - `cargo check -p llama-cpp-2 --no-default-features`
  - after committing, `cargo publish --workspace --verbose --dry-run`

  Verify that all of them pass.

  **Status:** all pass except the last. `cargo publish --workspace --verbose --dry-run` packages both crates, but verifying `llama-cpp-2` fails to compile: it resolves `llama-cpp-sys-2 0.1.162` from crates.io, which has the old bindings, because crate versions are not bumped in this change (out of scope, see proposal). Re-run it after the version bump.
- [ ] 8.2 Run smoke tests with local models: `simple` with `LLAMA_TEST_MODEL`, `embeddings` with `LLAMA_TEST_EMBED_MODEL`, and `mtmd` with the vision pair and a PNG image. Verify that each completes and gives output comparable to the `v1.2.0` build.
- [ ] 8.3 With every available `LLAMA_TEST_*` variable set, run `cargo test --features mtmd --lib -- --ignored --test-threads=1`. Verify that all ignored tests pass, and list in the PR the variables that were not set.
- [ ] 8.4 Run `openspec validate update-llama-cpp-b13435 --strict` and commit groups 6–8 as "Update llama.cpp to b13435: parameters and queries". Verify that validation passes and that `git rebase -x 'cargo build --workspace' HEAD~3` succeeds. In the PR description, list:
  - the breaking change: `FitExtraModel` struct literals, with the migration line from the design;
  - the behaviour inherited from upstream (proposal, Impact);
  - the `opencl` build-time download and `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH`;
  - the scenarios that were not run and why.

  **Status:** `openspec validate update-llama-cpp-b13435 --strict` passes and groups 6-7 are committed as "Update llama.cpp to b13435: parameters and queries" (the group 8 checks are not all done, see 8.1-8.3). `git rebase -x 'cargo build --workspace' HEAD~3` was not run: the work tree holds unrelated uncommitted changes (the archived `update-llama-cpp-v1-2-0` move) and git refuses to rebase over them. Each commit was built and tested before it was made.


## Workflow follow-up

- If `add-prebuilt-llama-cpp-linking` lands, its tag file must move to `b13435` to match this pin.
- Archive this change after the PR is merged and reviewed. `update-llama-cpp-v1-2-0` must be archived first (task 0.1).
