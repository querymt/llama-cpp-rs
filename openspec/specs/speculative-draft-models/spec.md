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
`LlamaModel` SHALL report which DFlash draft head the loader detected. The value is one of `None`, `Dflash`, `Dflash2`, `Dspark` or `Lilicorr`. Any value not known to the crate SHALL be reported as `Unknown(raw)` rather than panicking. The enum SHALL be `#[non_exhaustive]`, so that variants added for later upstream values are not breaking changes.

#### Scenario: Ordinary model
- **WHEN** `dflash_variant()` is called on a model that is not a DFlash draft model
- **THEN** it returns `DflashVariant::None`

#### Scenario: Unrecognised upstream value
- **WHEN** the vendored library returns a variant value that this crate does not map
- **THEN** `dflash_variant()` returns `DflashVariant::Unknown(value)`

#### Scenario: Exhaustive match needs a wildcard
- **WHEN** downstream code matches on `DflashVariant` without a wildcard arm
- **THEN** it fails to compile

### Requirement: DFlash selector top-k introspection
`LlamaModel` SHALL report how many candidate tokens the DFlash2 selector head keeps per block position, and SHALL return 0 when the model has no selector head.

#### Scenario: Model without selector head
- **WHEN** `dflash_selector_top_k()` is called on a non-DFlash2 model
- **THEN** it returns 0

### Requirement: Linked draft and target contexts
The crate SHALL create a draft context that references a target context (upstream `ctx_other`) only through a single owner of both contexts. The owner SHALL give exclusive access to one context at a time, so the two contexts cannot be decoded or encoded at the same time from safe code. No public API SHALL return a free-standing context that references another context.

#### Scenario: Create linked contexts
- **WHEN** a caller builds linked contexts from a target context, a draft model and context parameters
- **THEN** the draft context is created with the target as its paired context, and both are reachable through the owner

#### Scenario: Draft creation fails
- **WHEN** upstream refuses to create the draft context, for example because of an incompatible model
- **THEN** the caller gets a context-load error and gets the target context back unchanged

#### Scenario: Free-standing paired context unavailable
- **WHEN** downstream code calls `LlamaModel::new_context_with_ctx_other`
- **THEN** it fails to compile, because the function has been removed

#### Scenario: No simultaneous mutable access
- **WHEN** code tries to hold mutable references to both the target and the draft of one owner at the same time
- **THEN** it fails to compile

### Requirement: Draft contexts are freed before their target
Any crate type that owns a draft context linked to a target SHALL free the draft before the target, so dropping it never trips upstream's parent-outlives-children check.

#### Scenario: Drop linked contexts
- **WHEN** linked contexts built from a model whose draft shares the target's compute buffers are dropped
- **THEN** the process does not abort, and both contexts are released

#### Scenario: Drop MTP helper
- **WHEN** an `MtpSpeculative` built from linked contexts is dropped
- **THEN** the speculative state, then the draft context, then the target context are released, and the process does not abort

### Requirement: MTP helper accepts linked contexts
`MtpSpeculative` SHALL be constructible from linked contexts. It SHALL keep accepting a target and an independent draft context created without a paired context.

#### Scenario: MTP from linked contexts
- **WHEN** a caller builds `MtpSpeculative::from_linked` from linked contexts of an MTP model and runs begin, draft and accept
- **THEN** each call succeeds as it does with independent contexts

#### Scenario: Invalid MTP parameters
- **WHEN** `from_linked` is called with `n_min > n_max`
- **THEN** it returns `InvalidParams`
