# llama-cpp-sys

Raw bindings to llama.cpp with cuda support.

See [llama-cpp-2](https://crates.io/crates/llama-cpp-2) for a safe API.

## Vulkan builds

The `vulkan` feature compiles shaderc from source at build time, which downloads ~50 MB of sources (shaderc, glslang, SPIRV-Tools, SPIRV-Headers). To avoid network access, set `GGML_VULKAN_SHADERC_SOURCE_DIR` to point at a populated checkout of those sources. Requires CMake >= 3.22.1.

## OpenCL builds

The `opencl` feature needs OpenCL headers and a `libOpenCL` to link. When cross-compiling (for example for Android), set `OPENCL_INCLUDE_DIR` and `OPENCL_LIBRARY`.

Since llama.cpp `b13435`, an `opencl` build for Android arm64 (and Windows arm64) downloads Qualcomm's Adreno binary kernel library from `softwarecenter.qualcomm.com` at build time. A failed download is not fatal: the backend uses its built-in kernels. To build without network access, set `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF`; the build script passes it to CMake only when it is set, and the upstream default (`ON`) applies otherwise.
