# Spec Delta

## Purpose

Converting token sequences back into bytes, including how buffers grow and how the crate behaves when the output is larger than the upstream API can report.

## ADDED Requirements

### Requirement: Detokenize output overflow is reported explicitly
When upstream reports that the detokenized output would exceed the 32-bit length it can return, detokenization SHALL panic with a message saying the output is too large. It SHALL NOT overflow arithmetic or reserve an unbounded buffer. This matches the existing single-token behaviour.

#### Scenario: Overflow sentinel
- **WHEN** the upstream detokenize call returns `i32::MIN`
- **THEN** `detokenize_into` panics with a message saying the output is larger than 2 GB, in both debug and release builds

#### Scenario: Required size reported
- **WHEN** the upstream detokenize call returns a negative value other than `i32::MIN`
- **THEN** the buffer grows to at least the reported size, and the call is retried once

#### Scenario: Normal detokenization unchanged
- **WHEN** a caller detokenizes the tokens of a short prompt with an empty buffer
- **THEN** the bytes are identical to those before this change
