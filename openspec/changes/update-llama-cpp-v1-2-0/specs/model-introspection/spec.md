# Spec Delta

## Purpose

Read-only queries that report the architecture of a loaded model, such as layer counts and attention layout, so callers can size contexts and caches.

## ADDED Requirements

### Requirement: Sliding-window layer count
`LlamaModel` SHALL report how many of its layers use sliding-window attention, as computed by the pinned release. It SHALL return 0 for models without sliding-window layers.

#### Scenario: Model without sliding-window attention
- **WHEN** `n_layer_swa()` is called on a model whose sliding-window size `n_swa()` is 0
- **THEN** it returns 0

#### Scenario: Count bounded by layer count
- **WHEN** `n_layer_swa()` is called on any loaded model
- **THEN** the result is between 0 and `n_layer()` inclusive
