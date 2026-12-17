# batch-processing Specification

## Purpose

Covers how callers build token batches and submit them to a context for decoding or encoding: capacity limits, positions, per-token output flags, sequence membership, and how failures are reported.

## Requirements

### Requirement: Batch construction API preserved
`LlamaBatch` SHALL keep its public constructors and methods: `new(n_tokens, n_seq_max)`, `get_one(&[LlamaToken])`, `add`, `add_sequence`, `clear` and `n_tokens`. Their signatures SHALL be unchanged. `add` SHALL keep checking only capacity, so a token with an empty sequence list is still accepted when added. The `n_seq_max` argument SHALL have no effect: a token may carry more sequence ids than `n_seq_max`, and all of them SHALL be kept.

#### Scenario: Adding past capacity fails
- **WHEN** a caller creates `LlamaBatch::new(2, 1)` and adds three tokens
- **THEN** the third `add` returns `BatchAddError::InsufficientSpace(2)` and `n_tokens()` stays 2

#### Scenario: Empty get_one rejected
- **WHEN** a caller calls `LlamaBatch::get_one(&[])`
- **THEN** it returns `BatchAddError::EmptyBuffer`

#### Scenario: Clear resets count
- **WHEN** a caller adds tokens to a batch and then calls `clear()`
- **THEN** `n_tokens()` returns 0 and the full allocated capacity is available again

#### Scenario: More sequence ids than n_seq_max
- **WHEN** a caller creates `LlamaBatch::new(4, 1)` and adds a token with `seq_ids = [0, 1, 2]`
- **THEN** `add` returns `Ok(())`, and all three sequence ids are submitted when the batch is decoded

### Requirement: Batches are independent of any context
A `LlamaBatch` SHALL be creatable, fillable and droppable without a context. It SHALL be `Send` and `Sync`, and dropping it SHALL NOT call into llama.cpp.

#### Scenario: Batch dropped without a backend
- **WHEN** a caller creates and fills a `LlamaBatch` and drops it before any model or context exists
- **THEN** no llama.cpp function is invoked and no memory is leaked

### Requirement: Decode submits through the supported batch API
`LlamaContext::decode` SHALL submit every token of the batch with its token id, position, all of its sequence ids, and its output flag. It SHALL do this through llama.cpp's non-deprecated batch-processing entry point. Decode and encode SHALL NOT modify the batch.

#### Scenario: Multi-sequence token decoded
- **WHEN** a token is added with `seq_ids = [0, 1]` and decoded
- **THEN** both sequences 0 and 1 contain that token at the given position afterwards

#### Scenario: Output flag controls logits availability
- **WHEN** a batch is decoded where only the last token has `logits = true`
- **THEN** `get_logits_ith` returns `n_vocab` logits for the last batch index and panics with "invalid logit index" for any index whose output flag was false

#### Scenario: Batch unchanged by decode
- **WHEN** a caller decodes a batch, whether it succeeds or fails
- **THEN** the batch's tokens, positions, sequence ids, output flags and `n_tokens()` are the same as before the call

### Requirement: Implicit positions for get_one batches
A batch created with `get_one` SHALL put every token on sequence 0 and SHALL request output only for its last token. Each time it is submitted, its positions SHALL continue from the current end of sequence 0 in the context's memory. Positions SHALL be resolved again on every submission and SHALL NOT be stored on the batch.

#### Scenario: Consecutive get_one decodes
- **WHEN** a caller decodes `get_one(&[a, b, c])` on an empty context and then `get_one(&[d])`
- **THEN** sequence 0 holds positions 0 to 3 in that order, and logits are available for the last token of each call

#### Scenario: Same get_one batch decoded twice
- **WHEN** a caller decodes `get_one(&[a])` on an empty context and then decodes the same batch again
- **THEN** sequence 0 holds `a` at positions 0 and 1

#### Scenario: Resubmitting after a KV-cache edit
- **WHEN** a caller decodes `get_one(&[a, b])` on an empty context, removes position 1 from sequence 0, and decodes the same batch again
- **THEN** the second decode places `a` and `b` at positions 1 and 2

#### Scenario: Context without memory
- **WHEN** a `get_one` batch is submitted to a context that has no KV memory (for example an encoder-only embedding context)
- **THEN** positions start at 0

### Requirement: Encode submits through the supported batch API
`LlamaContext::encode` SHALL submit the batch to the encoder through llama.cpp's non-deprecated batch-processing entry point. Token, position, sequence and output semantics SHALL match decode.

#### Scenario: Embedding model encode
- **WHEN** an embedding model context encodes a batch with two sequences that both have output enabled
- **THEN** `embeddings_seq_ith(0)` and `embeddings_seq_ith(1)` both return vectors of the model's embedding size

### Requirement: Processing result mapping
Results from the vendored processing call SHALL map as follows:
- 0 → `Ok`
- 1 → `NoKvCacheSlot`
- -1 → `NTokensZero`
- any other value → `Unknown(code)`

#### Scenario: Empty batch
- **WHEN** a caller decodes a batch with zero tokens
- **THEN** the result is `Err(DecodeError::NTokensZero)`

### Requirement: Invalid batches rejected before submission
Decode and encode SHALL reject batches the crate can tell are invalid with `InvalidBatch(reason)` before submitting them, leaving the context's memory unchanged. The reasons are `TooManyTokens { n_tokens, n_batch }`, `InvalidToken { index }`, `InvalidSeqId { index, seq_id }`, `NoSequence { index }`, and `Rejected { index }` for any other entry the vendored batch API refuses.

**BREAKING**: `InvalidBatch` is a new variant on both `DecodeError` and `EncodeError`.

#### Scenario: Batch larger than context batch size
- **WHEN** a caller decodes a batch holding more tokens than the context's `n_batch`
- **THEN** the result is `Err(DecodeError::InvalidBatch(InvalidBatchReason::TooManyTokens { n_tokens, n_batch }))` with the actual counts, and the context memory is unchanged

#### Scenario: Sequence id out of range
- **WHEN** a caller decodes a batch whose token at index 2 has a sequence id greater than or equal to the context's `n_seq_max`
- **THEN** the result is `Err(DecodeError::InvalidBatch(InvalidBatchReason::InvalidSeqId { index: 2, seq_id }))`, and the context memory is unchanged

#### Scenario: Token id out of vocabulary
- **WHEN** a caller decodes a batch whose token at index 0 is outside `[0, n_vocab)`
- **THEN** the result is `Err(DecodeError::InvalidBatch(InvalidBatchReason::InvalidToken { index: 0 }))`, and the context memory is unchanged

#### Scenario: Token without a sequence
- **WHEN** a caller adds a token with `seq_ids = []` and decodes the batch
- **THEN** the result is `Err(DecodeError::InvalidBatch(InvalidBatchReason::NoSequence { index: 0 }))`

### Requirement: Non-exhaustive error enums
`DecodeError`, `EncodeError` and `InvalidBatchReason` SHALL be `#[non_exhaustive]`, so variants can be added later without a breaking change.

**BREAKING**: downstream matches on `DecodeError` or `EncodeError` need a wildcard arm.

#### Scenario: Exhaustive match needs a wildcard
- **WHEN** downstream code matches on `DecodeError` without a wildcard arm
- **THEN** compilation fails

### Requirement: Repeated decodes reuse context resources
Repeated decode and encode calls on the same context SHALL NOT allocate a new native batch object per call. Any native batch object the context owns SHALL be released when the context is dropped.

#### Scenario: Long generation loop
- **WHEN** a caller decodes 10,000 single-token batches on one context and then drops it
- **THEN** the context creates its native batch exactly once, and frees it when the context is dropped