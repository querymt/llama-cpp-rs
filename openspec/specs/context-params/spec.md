# context-params Specification

## Purpose

Defines the public builder surface for context creation parameters, and requires that it expose only parameters the vendored llama.cpp release actually honours.

## Requirements

### Requirement: No KV-cache defragmentation threshold parameter
`LlamaContextParams` SHALL NOT expose a KV-cache defragmentation threshold setter or getter, because the vendored llama.cpp no longer has that parameter. **BREAKING**: `with_defrag_thold` and `defrag_thold` are removed. Callers delete those calls; upstream manages the KV cache automatically and offers no replacement.

#### Scenario: Removed accessor fails to compile
- **WHEN** downstream code calls `LlamaContextParams::default().with_defrag_thold(0.1)`
- **THEN** compilation fails with an unresolved method error

### Requirement: Default context parameters come from upstream
`LlamaContextParams::default()` SHALL start from the vendored release's default context parameters, so fields this crate does not wrap keep upstream's defaults.

#### Scenario: Unwrapped field keeps upstream default
- **WHEN** a caller builds `LlamaContextParams::default()` and creates a context
- **THEN** every field the caller did not set equals the value returned by the vendored release's default context parameters, including fields added in v1.1.0 such as the MoE cache CPU share