# Spec Delta

## Purpose

Read-only queries that report the architecture of a loaded model, such as layer counts and attention layout, so callers can size contexts and caches.

## ADDED Requirements

### Requirement: On-demand tensor size
With the `common` feature, `LlamaModel` SHALL report the bytes of its host tensors that are read on demand from the mapped file instead of being loaded, as computed by the pinned release. It SHALL return 0 for a model that has no such tensors.

#### Scenario: Model without on-demand tensors
- **WHEN** `lazy_size()` is called on a model loaded with the lazy mode off
- **THEN** it returns 0

#### Scenario: Bounded by model size
- **WHEN** `lazy_size()` is called on any loaded model
- **THEN** the result is less than or equal to the model's size in bytes
