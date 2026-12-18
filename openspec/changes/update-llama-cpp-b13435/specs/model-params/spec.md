# Spec Delta

## Purpose

Defines the public builder surface for model loading parameters, so that callers can set every loading switch of the vendored llama.cpp release that affects where and how weights are placed and checked.

## ADDED Requirements

### Requirement: Extra buffer types switch
`LlamaModelParams` SHALL let callers turn the extra buffer types (used for weight repacking on the CPU) on and off, and read the setting back. The default SHALL equal the vendored release's default.

#### Scenario: Default equals upstream
- **WHEN** a caller reads `use_extra_bufts()` on `LlamaModelParams::default()`
- **THEN** it equals the value in the vendored release's default model parameters

#### Scenario: Setter reflected in getter
- **WHEN** a caller chains `.with_use_extra_bufts(false)`
- **THEN** `use_extra_bufts()` returns false, and no other parameter changes

### Requirement: Tensor validation switch
`LlamaModelParams` SHALL let callers turn validation of the model's tensor data on and off, and read the setting back. The default SHALL equal the vendored release's default.

#### Scenario: Default equals upstream
- **WHEN** a caller reads `check_tensors()` on `LlamaModelParams::default()`
- **THEN** it equals the value in the vendored release's default model parameters

#### Scenario: Valid model loads with validation
- **WHEN** a caller loads a valid GGUF with `.with_check_tensors(true)`
- **THEN** the load succeeds
