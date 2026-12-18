# Spec Delta

## ADDED Requirements

### Requirement: Measured delta-KL probe rows
The builder SHALL accept and own a list of measured delta-KL probe rows, each with a tensor name, a tensor type and a delta-KL value, and SHALL keep them valid for the whole quantization call. The vendored release uses them to score types in the target-bpw / target-size search. A tensor name that contains a NUL byte SHALL be rejected when the row is created.

#### Scenario: Rows passed to the vendored library
- **WHEN** a caller sets two probe rows and the builder is converted to the vendored parameters
- **THEN** the vendored parameters point to an array with those two rows in order, followed by an end marker

#### Scenario: Empty list passed as absent
- **WHEN** the probe rows are never set or are set to an empty collection
- **THEN** the vendored library sees no probe rows

#### Scenario: Name with NUL
- **WHEN** a caller creates a probe row whose tensor name contains a NUL byte
- **THEN** creation returns an error

#### Scenario: Repeated row
- **WHEN** a caller quantizes with a target bpw and two probe rows that have the same tensor name and type
- **THEN** `model_quantize` returns an error
