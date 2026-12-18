# Spec Delta

## ADDED Requirements

### Requirement: Output-count limits
`LlamaContextParams` SHALL let callers set and read the maximum number of outputs in a ubatch and the maximum number of outputs per sequence. The defaults SHALL equal the vendored release's defaults, where 0 means "the batch size" for the first and "the ubatch limit" for the second.

#### Scenario: Defaults equal upstream
- **WHEN** a caller reads `n_outputs_max()` and `n_outputs_max_per_seq()` on `LlamaContextParams::default()`
- **THEN** both equal the values in the vendored release's default context parameters

#### Scenario: Setters reflected in getters
- **WHEN** a caller chains `.with_n_outputs_max(8).with_n_outputs_max_per_seq(2)`
- **THEN** the getters return 8 and 2, and no other parameter changes

#### Scenario: Context created with limits
- **WHEN** a caller creates a context with `n_outputs_max` set to 1 and decodes a prompt that requests logits for its last token only
- **THEN** the decode succeeds and the logits of that token can be read
