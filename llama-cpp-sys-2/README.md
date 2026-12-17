# llama-cpp-sys

Raw bindings to llama.cpp with cuda support.

See [llama-cpp-2](https://crates.io/crates/llama-cpp-2) for a safe API.

## Vulkan builds

The `vulkan` feature compiles shaderc from source at build time, which downloads ~50 MB of sources (shaderc, glslang, SPIRV-Tools, SPIRV-Headers). To avoid network access, set `GGML_VULKAN_SHADERC_SOURCE_DIR` to point at a populated checkout of those sources. Requires CMake >= 3.22.1.
