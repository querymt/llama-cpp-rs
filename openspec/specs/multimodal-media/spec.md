# multimodal-media Specification

## Purpose

Covers standalone multimodal (mtmd) helpers that do not require driving an audio-generation pipeline: attaching transcripts to audio bitmaps, probing media metadata, resampling streamed audio, and inspecting a loaded audio-generation projector's capabilities.

## Requirements

### Requirement: Feature gating
All multimodal helpers in this capability SHALL be available only when the crate's `mtmd` feature is enabled.

#### Scenario: Feature disabled
- **WHEN** the crate is built without the `mtmd` feature
- **THEN** none of the multimodal helper types or functions are exported

### Requirement: Audio bitmap transcript
`MtmdBitmap` SHALL allow callers to attach an optional transcript to a bitmap. Supported speaker-cloning models use it. Setting a transcript SHALL replace any previous one. Text containing an interior NUL byte SHALL be rejected.

#### Scenario: Set transcript
- **WHEN** a caller calls `set_transcript("hello world")` on an audio bitmap
- **THEN** the call returns `Ok(())` and the bitmap remains usable for tokenization

#### Scenario: NUL in transcript
- **WHEN** a caller calls `set_transcript` with text containing `\0`
- **THEN** it returns an error and the existing transcript is unchanged

### Requirement: Media metadata probing
The crate SHALL provide a function that reads only the headers of an in-memory media buffer and returns its kind (image, audio, video or unknown). The result also includes, where applicable:
- width and height
- source sample rate
- duration, absent when unknown
- frame count, absent when unknown

Unrecognised formats SHALL produce an error rather than a panic.

#### Scenario: WAV buffer
- **WHEN** a caller probes a valid 16 kHz mono WAV buffer that lasts 2 seconds
- **THEN** the result has kind `Audio`, `sample_rate` 16000 and a duration of about 2.0 seconds

#### Scenario: Unrecognised bytes
- **WHEN** a caller probes a fixed 64-byte buffer of `0xAB` bytes, which matches no supported image, audio or video signature
- **THEN** the function returns an unrecognised-format error

### Requirement: Streaming audio resampler
The crate SHALL provide a resampler for mono 32-bit float PCM from an input rate to an output rate. It SHALL keep state between calls so a stream can be fed in chunks. Construction SHALL fail for non-positive rates.

#### Scenario: Invalid rate
- **WHEN** a caller creates a resampler with an input rate of 0
- **THEN** construction returns an error

#### Scenario: Passthrough
- **WHEN** a caller creates a resampler from 16000 to 16000 and processes 1,000 samples
- **THEN** the output is the same 1,000 samples

#### Scenario: Downsampling stream
- **WHEN** a caller resamples 48,000 samples at 48 kHz to 16 kHz in ten equal chunks
- **THEN** the total number of output samples is within a small filter-latency margin of 16,000

#### Scenario: Empty input
- **WHEN** a caller processes an empty slice, in passthrough or resampling mode
- **THEN** the call returns an empty output slice without error

### Requirement: Resampler output lifetime safety
Each resampler output slice SHALL stay valid only until the next call on that resampler and while its input slice is alive. The API SHALL enforce both constraints at compile time.

#### Scenario: Output outlives next call
- **WHEN** code holds an output slice and then calls `process` on the same resampler again
- **THEN** compilation fails with a borrow error

### Requirement: Audio-generation model info
`MtmdContext` SHALL report the loaded projector's audio-generation info:
- pipeline type, with `None` when audio generation is unsupported and `Unknown(raw)` for unmapped values
- output sample rate and channel count
- model variant name, absent when the vendored library reports none or an empty name
- number of predefined voices

#### Scenario: Vision-only projector
- **WHEN** a caller queries the info of a vision-only projector
- **THEN** the type is `None`, `n_voices` is 0 and `model_variant` is absent

### Requirement: Predefined voices
`MtmdContext` SHALL list predefined voice names by index, where index 0 is the default voice and an index out of range returns nothing. It SHALL return a predefined voice by name, matched case-insensitively, as an owned bitmap usable as a speaker reference.

#### Scenario: Index out of range
- **WHEN** a caller requests the voice name at index `n_voices`
- **THEN** the result is `None`

#### Scenario: Unknown voice name
- **WHEN** a caller requests a voice named "does-not-exist"
- **THEN** the result is a not-found error, and no bitmap is allocated

### Requirement: Letter-to-sound lookup
`MtmdContext` SHALL return a word's pronunciation from the projector's letter-to-sound model as space-separated phonemes. It SHALL return nothing when the model has no letter-to-sound model or no pronunciation for the word. The result SHALL never be truncated, whatever its length.

#### Scenario: No letter-to-sound model
- **WHEN** a caller asks a projector without a letter-to-sound model for the pronunciation of "hello"
- **THEN** the result is `Ok(None)`

#### Scenario: Long pronunciation
- **WHEN** the pronunciation is longer than the initial internal buffer
- **THEN** the full pronunciation is returned