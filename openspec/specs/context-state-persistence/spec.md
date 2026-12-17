# context-state-persistence Specification

## Purpose

Covers saving and restoring a context's state (memory, logits, embeddings, RNG) to in-memory buffers and to session files, so that callers can checkpoint and resume inference.

## Requirements

### Requirement: Session file API preserved
`save_session_file` and `load_session_file` SHALL keep their public signatures. Files written by one SHALL be readable by the other and by `state_load_file`, and the reverse.

#### Scenario: Round-trip through session file
- **WHEN** a caller decodes a prompt, calls `save_session_file(path, &tokens)`, creates a fresh context on the same model, and calls `load_session_file(path, max)`
- **THEN** the returned tokens equal the saved tokens, and decoding the next token produces the same logits as in the original context

#### Scenario: Interchangeable with state_*_file
- **WHEN** a file is written with `save_session_file` and read with `state_load_file`
- **THEN** loading succeeds and returns the same tokens

### Requirement: State size query
`get_state_size` SHALL return an upper bound on the bytes needed to hold the context's full state.

#### Scenario: Size bounds copied bytes
- **WHEN** a caller allocates `get_state_size()` bytes and calls `copy_state_data` into that buffer
- **THEN** the returned byte count is greater than zero and less than or equal to `get_state_size()`

### Requirement: Bounded state copy and restore
`copy_state_data` and `set_state_data` SHALL keep their public signatures. The copy SHALL write at most `get_state_size()` bytes. The restore SHALL read only within the bounds of the given slice.

#### Scenario: In-memory round trip
- **WHEN** a caller copies the state of context A into a buffer and calls `set_state_data` on a fresh context B of the same model with that buffer, truncated to the copied length
- **THEN** B's next-token logits match A's, and the returned read count equals the copied length

#### Scenario: Truncated buffer does not overread
- **WHEN** a caller calls `set_state_data` with a slice shorter than the stored state
- **THEN** the call reads no bytes beyond the slice and returns 0 to signal that the restore failed