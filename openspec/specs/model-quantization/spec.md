# model-quantization Specification

## Purpose

Lets callers quantize a GGUF model file to another file from Rust. Every quantization parameter the vendored llama.cpp supports is configurable through a safe builder that owns all of its referenced data.

## Requirements

### Requirement: Upstream default quantization parameters
`QuantizeParams::default()` SHALL equal the vendored release's default quantization parameters. That means:
- target type Q8_0
- output and token-embedding types unset
- output tensor quantized, `max_buf_size` at the upstream default
- target bpw and target size disabled (-1)
- every list, file and callback input empty

#### Scenario: Defaults inspected
- **WHEN** a caller constructs `QuantizeParams::default()` and reads its getters
- **THEN** `ftype()` is `LlamaFtype::MostlyQ8_0`, `quantize_output_tensor()` is true, `allow_requantize()` is false, `target_bpw()` is `None` and `target_size()` is `None`

### Requirement: Scalar quantization options
The builder SHALL let callers set:
- thread count and target file type
- output-tensor type and token-embedding type
- the allow-requantize, quantize-output, only-copy, pure, keep-split and dry-run flags
- max buffer size
- target bits-per-weight and target file size in bytes

#### Scenario: Setters reflected in getters
- **WHEN** a caller chains `.with_ftype(LlamaFtype::MostlyQ4KM).with_nthread(8).with_dry_run(true).with_target_bpw(4.5)`
- **THEN** the corresponding getters return `MostlyQ4KM`, 8, true and `Some(4.5)`

### Requirement: Owned list inputs
The builder SHALL accept and own the following, keeping them valid for the whole quantization call:
- named importance-matrix, activation and statistics data
- statistics schema names
- metadata overrides
- tensor-type overrides by name pattern
- excluded tensor types
- layer indices to prune

#### Scenario: Builder outlives source data
- **WHEN** a caller passes an importance matrix built from temporary `String`s and `Vec<f32>`s, drops the temporaries, and then quantizes
- **THEN** quantization reads the full importance-matrix data, with no use-after-free

#### Scenario: Empty lists passed as absent
- **WHEN** a list input is never set or is set to an empty collection
- **THEN** the vendored library sees that input as absent

### Requirement: Checkpoint state file
The builder SHALL let callers choose how the target-bpw search is checkpointed:
- disabled, which is the default
- enabled with the vendored library's default file name
- enabled with an explicit path

It SHALL reject paths that contain an interior NUL byte.

#### Scenario: Disabled by default
- **WHEN** a caller never configures a state file
- **THEN** the vendored library sees no state file, and checkpointing is off

#### Scenario: Default state file name
- **WHEN** a caller selects `QuantizeStateFile::DefaultName`
- **THEN** the vendored library sees checkpointing enabled with an empty file name, which makes it use its default file name

#### Scenario: Explicit state file path
- **WHEN** a caller selects `QuantizeStateFile::Path("run.state")`
- **THEN** the vendored library sees `run.state` as the checkpoint path

#### Scenario: Path with NUL
- **WHEN** a caller sets a state-file path containing a NUL byte
- **THEN** the setter returns an error and the builder is unchanged

### Requirement: Abort callback
The builder SHALL accept a Rust closure that quantization polls periodically. When the closure returns true, quantization SHALL stop and report an error. A panic inside the closure SHALL NOT unwind across the FFI boundary.

#### Scenario: Abort requested
- **WHEN** a caller quantizes with an abort callback that returns true on its first call
- **THEN** `model_quantize` returns an error, and the output file is incomplete or absent

#### Scenario: Panicking callback
- **WHEN** the abort callback panics
- **THEN** the panic is caught, treated as an abort request, and `model_quantize` returns an error without crashing the process

### Requirement: Quantize a model file
`model_quantize(input, output, &params)` SHALL quantize the input GGUF to the output path. It SHALL return `Ok(())` when the vendored library reports success and a `QuantizeError` otherwise. Paths that cannot be converted to C strings SHALL be rejected before any work starts.

#### Scenario: Successful dry run
- **WHEN** a caller runs `model_quantize` with `dry_run = true` on a valid GGUF
- **THEN** it returns `Ok(())` and no output file is written

#### Scenario: Missing input file
- **WHEN** the input path does not exist
- **THEN** `model_quantize` returns `Err(QuantizeError::Failed)`

### Requirement: Tensor type values
`GgmlType` SHALL have a variant for every tensor type the vendored release defines, and SHALL convert to and from the vendored values. Values it does not recognise SHALL be preserved as `Unknown(raw)`. It SHALL be `#[non_exhaustive]` and SHALL be separate from `KvCacheType`.

#### Scenario: Known type round trip
- **WHEN** each vendored tensor type value is converted to `GgmlType` and back
- **THEN** the original value is returned, and no value maps to `Unknown`

#### Scenario: Unrecognised tensor type
- **WHEN** a value outside the vendored tensor types is converted to `GgmlType`
- **THEN** the result is `GgmlType::Unknown(value)`, and converting it back returns `value`

### Requirement: File type naming
`LlamaFtype` SHALL convert to and from the vendored file-type values. Values it does not recognise SHALL be preserved as `Unknown(raw)`. It SHALL expose the upstream human-readable name for each type.

#### Scenario: Name lookup
- **WHEN** a caller calls `LlamaFtype::MostlyQ4KM.name()`
- **THEN** it returns the same string the vendored file-type naming function returns for that type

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
