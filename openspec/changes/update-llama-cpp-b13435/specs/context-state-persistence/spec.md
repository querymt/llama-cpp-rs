# Spec Delta

## ADDED Requirements

### Requirement: Sequence-state compatibility id
With the `common` feature, `LlamaContext` SHALL report the vendored release's compatibility id for sequence states. The id depends on the sequence-state layout and the position-encoding settings of the context, and not on the tokens in it. The documentation SHALL state that equal ids do not prove that the model weights and adapters match.

#### Scenario: Same model and parameters
- **WHEN** two contexts are created from the same model with the same parameters
- **THEN** `state_seq_compat_id()` returns the same value for both

#### Scenario: Independent of tokens
- **WHEN** a caller reads the id, decodes a prompt, and reads the id again
- **THEN** both values are equal

#### Scenario: Different layout
- **WHEN** two contexts are created from the same model with different numbers of recurrent-state snapshots per sequence
- **THEN** their ids differ
