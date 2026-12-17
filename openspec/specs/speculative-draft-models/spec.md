# speculative-draft-models Specification

## Purpose

Covers speculative-decoding support: integrating same-model MTP drafting with batches decoded by the target context, and reporting which DFlash draft-model variant a loaded model is.

## Requirements

### Requirement: MTP process accepts sequence-0 token batches
`MtpSpeculative::process` SHALL keep its public signature. It SHALL accept any `LlamaBatch` with explicit positions whose tokens all belong only to sequence 0, and feed every token, position and output flag to the drafter.

#### Scenario: Prompt batch processed
- **WHEN** a caller decodes a prompt batch with `add_sequence(tokens, 0, false)` on the target context and then calls `process(&batch)`
- **THEN** the call returns `Ok(())`, and a following `draft` call can propose tokens

### Requirement: MTP process rejects incompatible batches
`MtpSpeculative::process` SHALL reject a batch that:
- is empty,
- contains a token on any sequence other than exactly sequence 0, or
- has no explicit positions (a batch created with `get_one`).

It SHALL return the invalid-argument status error and leave the drafter state unchanged.

#### Scenario: Multi-sequence batch rejected
- **WHEN** `process` is called with a batch containing a token whose `seq_ids` is `[0, 1]`
- **THEN** it returns `Err(MtpSpeculativeError::Status(-1))`, the invalid-argument status

#### Scenario: Empty batch rejected
- **WHEN** `process` is called with a batch of zero tokens
- **THEN** it returns the invalid-argument status error

#### Scenario: get_one batch rejected
- **WHEN** `process` is called with a batch created by `LlamaBatch::get_one`, whether or not it has been decoded
- **THEN** it returns `Err(MtpSpeculativeError::Status(-1))`

### Requirement: DFlash variant introspection
`LlamaModel` SHALL report which DFlash draft head the loader detected. The value is one of `None`, `Dflash`, `Dflash2`, `Dspark` or `Lilicorr`. Any value not known to the crate SHALL be reported as `Unknown(raw)` rather than panicking.

#### Scenario: Ordinary model
- **WHEN** `dflash_variant()` is called on a model that is not a DFlash draft model
- **THEN** it returns `DflashVariant::None`

#### Scenario: Unrecognised upstream value
- **WHEN** the vendored library returns a variant value that this crate does not map
- **THEN** `dflash_variant()` returns `DflashVariant::Unknown(value)`

### Requirement: DFlash selector top-k introspection
`LlamaModel` SHALL report how many candidate tokens the DFlash2 selector head keeps per block position, and SHALL return 0 when the model has no selector head.

#### Scenario: Model without selector head
- **WHEN** `dflash_selector_top_k()` is called on a non-DFlash2 model
- **THEN** it returns 0