# vendored-llama-cpp Specification

## Purpose

Defines which llama.cpp release the sys crate vendors and builds, how the Rust bindings to it are produced, and the guarantee that the safe crate depends only on entry points that release still supports.

## Requirements

### Requirement: Pinned upstream release
The `llama-cpp-sys-2` crate SHALL build llama.cpp from the git submodule pinned to the upstream release tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf`.

#### Scenario: Submodule pointer matches the release tag
- **WHEN** a maintainer inspects the superproject's recorded submodule commit for `llama-cpp-sys-2/llama.cpp`
- **THEN** it is `7b923e60af99239b876f33c192b736623ab573cf`, which is the commit tagged `v1.2.0` upstream

#### Scenario: Fresh clone builds the pinned release
- **WHEN** the repository is cloned with `--recursive` and the workspace is built with default features
- **THEN** the build compiles llama.cpp sources from the `v1.2.0` commit and succeeds

### Requirement: Build excludes optional upstream components
The sys crate's build SHALL explicitly disable the upstream subprocess support, the bundled chat UI and the `llama-connect` tool, whatever their platform defaults are. It SHALL NOT pass options the pinned release no longer defines.

#### Scenario: Optional components disabled
- **WHEN** the sys crate is built with default features on any supported platform
- **THEN** CMake is configured with `LLAMA_SUBPROCESS`, `LLAMA_BUILD_UI` and `LLAMA_CONNECT` set to OFF, and without `LLAMA_CURL`

### Requirement: Bindings match the vendored headers
The checked-in Rust bindings SHALL be regenerated from the vendored headers and SHALL NOT declare any symbol the pinned release removed.

#### Scenario: Removed symbols are absent from bindings
- **WHEN** the generated bindings are searched for `llama_load_model_from_file`, `llama_new_context_with_model`, `llama_free_model`, `llama_get_state_size` or `defrag_thold`
- **THEN** none of them are found

#### Scenario: New symbols are present in bindings
- **WHEN** the generated bindings are searched for `llama_model_n_layer_swa`, `LLAMA_FTYPE_MOSTLY_PTQ1_0`, `GGML_TYPE_PTQ1_0`, `MTMD_GEN_AUDIO_TYPE_REVERB` and the `audio_resample_sinc` field of `mtmd_helper_init_opt`
- **THEN** all of them are declared

#### Scenario: Regenerating bindings produces no diff
- **WHEN** `cargo run --bin generate-bindings` is run on a clean checkout
- **THEN** `git diff --exit-code` reports no changes

### Requirement: Safe crate uses only supported entry points
`llama-cpp-2` and the sys crate's C++ wrapper SHALL compile against the pinned release, and SHALL NOT call any upstream function that the release has removed or marked deprecated.

#### Scenario: Wrapper compiles with no deprecation warnings
- **WHEN** the workspace is built and the C++ compiler output for `wrapper_common.cpp` is inspected
- **THEN** it contains no warnings that a deprecated llama.cpp API is in use

### Requirement: Model and context lifecycle behaviour preserved
Loading a model from a file, creating a context from a model, and freeing either SHALL keep their existing public signatures and observable behaviour.

#### Scenario: Load, create context, drop
- **WHEN** a caller loads a valid GGUF with `LlamaModel::load_from_file`, creates a context with `new_context`, and then drops both
- **THEN** each call succeeds and the resources are released without a double free or a leak

#### Scenario: Model dimension queries unchanged
- **WHEN** a caller queries `n_ctx_train()` and `n_embd()` on a loaded model
- **THEN** the values equal the model's training context length and embedding size, as before the update

### Requirement: Memory fitting supports single-file models
Fitting model and context parameters to device memory SHALL keep its existing public interface and SHALL fit a model given as a single file path.

#### Scenario: Fit params with one model path
- **WHEN** a caller requests parameter fitting for a single GGUF path
- **THEN** the fit returns one of the documented success, failure or error statuses, and on success updates the parameters in place

### Requirement: Static multimodal builds link the image decoder
When the `mtmd` feature is built statically, the sys crate SHALL link every vendored static library that the multimodal library depends on, including the image decoder. Downstream binaries SHALL then link without unresolved symbols.

#### Scenario: Static mtmd link
- **WHEN** the workspace is built and tested with `--features mtmd` and static linking (the default)
- **THEN** the link succeeds with no unresolved image-decoder symbols, and decoding an image buffer through the multimodal API works

#### Scenario: Shared build unaffected
- **WHEN** the sys crate is built with `dynamic-link` and `mtmd`
- **THEN** it does not try to link the vendored image-decoder archive separately

### Requirement: Vulkan shader compiler source is configurable
When building with the `vulkan` feature, the build SHALL pass a caller-provided local shader-compiler source directory through to CMake, so Vulkan builds can run without network access. It SHALL NOT require host shader-compiler tools or SPIR-V header packages that the pinned release no longer uses.

#### Scenario: Local shaderc checkout
- **WHEN** `GGML_VULKAN_SHADERC_SOURCE_DIR` is set in the environment of a `vulkan` build
- **THEN** CMake is configured with that value, and changing the variable re-runs the build script

#### Scenario: Android Vulkan without glslc
- **WHEN** an Android `vulkan` build runs without `VULKAN_GLSLC`, `glslc` on `PATH`, or `SPIRV_HEADERS_DIR`
- **THEN** the build script does not fail for lack of them
