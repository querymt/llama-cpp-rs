# Spec Delta

## MODIFIED Requirements

### Requirement: Pinned upstream release
The `llama-cpp-sys-2` crate SHALL build llama.cpp from the git submodule pinned to the upstream release tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf`.

#### Scenario: Submodule pointer matches the release tag
- **WHEN** a maintainer inspects the superproject's recorded submodule commit for `llama-cpp-sys-2/llama.cpp`
- **THEN** it is `7b923e60af99239b876f33c192b736623ab573cf`, which is the commit tagged `v1.2.0` upstream

#### Scenario: Fresh clone builds the pinned release
- **WHEN** the repository is cloned with `--recursive` and the workspace is built with default features
- **THEN** the build compiles llama.cpp sources from the `v1.2.0` commit and succeeds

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

## ADDED Requirements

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
