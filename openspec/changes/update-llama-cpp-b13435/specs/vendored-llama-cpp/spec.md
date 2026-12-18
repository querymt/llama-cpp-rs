# Spec Delta

## MODIFIED Requirements

### Requirement: Pinned upstream release
The `llama-cpp-sys-2` crate SHALL build llama.cpp from the git submodule pinned to the upstream nightly tag `b13435`, commit `0c93da0d76cbbb62489684e048407cfeff73bd31`.

#### Scenario: Submodule pointer matches the release tag
- **WHEN** a maintainer inspects the superproject's recorded submodule commit for `llama-cpp-sys-2/llama.cpp`
- **THEN** it is `0c93da0d76cbbb62489684e048407cfeff73bd31`, which is the commit tagged `b13435` upstream

#### Scenario: Fresh clone builds the pinned release
- **WHEN** the repository is cloned with `--recursive` and the workspace is built with default features
- **THEN** the build compiles llama.cpp sources from the `b13435` commit and succeeds

### Requirement: Bindings match the vendored headers
The checked-in Rust bindings SHALL be regenerated from the vendored headers and SHALL NOT declare any symbol the pinned release removed.

#### Scenario: Removed symbols are absent from bindings
- **WHEN** the generated bindings are searched for `llama_load_model_from_file`, `llama_new_context_with_model`, `llama_free_model`, `llama_get_state_size` or `defrag_thold`
- **THEN** none of them are found

#### Scenario: New symbols are present in bindings
- **WHEN** the generated bindings are searched for `llama_model_probe_data`, the `dkl_probes` field of `llama_model_quantize_params`, `llama_rs_moe_cache_fit`, the `shares_compute` field of `llama_rs_fit_extra`, `llama_rs_memory_available`, `llama_rs_state_seq_compat_id` and `llama_rs_model_lazy_size`
- **THEN** all of them are declared

#### Scenario: Regenerating bindings produces no diff
- **WHEN** `cargo run --bin generate-bindings` is run on a clean checkout
- **THEN** `git diff --exit-code` reports no changes

## ADDED Requirements

### Requirement: OpenCL kernel-library download is optional
When building with the `opencl` feature, the build SHALL pass a caller-provided setting for the pinned release's build-time download of the Adreno binary kernel library through to CMake, so that builds can run without network access.

#### Scenario: Download turned off
- **WHEN** `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF` is set in the environment of an `opencl` build
- **THEN** CMake is configured with that value, and changing the variable re-runs the build script

#### Scenario: Variable unset
- **WHEN** an `opencl` build runs without the variable
- **THEN** the build script does not pass the option, and the pinned release's default applies
