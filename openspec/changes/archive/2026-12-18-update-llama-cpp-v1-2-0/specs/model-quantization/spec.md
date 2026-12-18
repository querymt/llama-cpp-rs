# Spec Delta

## ADDED Requirements

### Requirement: Ternary PTQ1_0 types
`LlamaFtype` and `GgmlType` SHALL each have a named variant for the PTQ1_0 ternary type (group size 128) that the pinned release defines. Both SHALL round-trip through their vendored values, and the file type SHALL be usable as a quantization target.

#### Scenario: PTQ1_0 file type round trip
- **WHEN** the vendored `LLAMA_FTYPE_MOSTLY_PTQ1_0` value is converted to `LlamaFtype` and back
- **THEN** the result is `LlamaFtype::MostlyPtq1_0`, and converting it back gives the original value

#### Scenario: PTQ1_0 tensor type round trip
- **WHEN** the vendored `GGML_TYPE_PTQ1_0` value is converted to `GgmlType` and back
- **THEN** the result is `GgmlType::Ptq1_0`, and converting it back gives the original value

#### Scenario: Sparse tensor-type range
- **WHEN** every value from 0 up to the vendored tensor-type count is converted to `GgmlType`
- **THEN** exactly the values that the vendored header defines map to named variants, and every other value maps to `Unknown(value)`

#### Scenario: PTQ1_0 name lookup
- **WHEN** a caller calls `LlamaFtype::MostlyPtq1_0.name()`
- **THEN** it returns the same string as the vendored file-type naming function
