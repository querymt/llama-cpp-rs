# Spec Delta

## MODIFIED Requirements

### Requirement: Audio-generation model info
`MtmdContext` SHALL report the loaded projector's audio-generation info:
- pipeline type, with `None` when audio generation is unsupported and `Unknown(raw)` for unmapped values
- output sample rate and channel count
- model variant name, absent when the vendored library reports none or an empty name
- number of predefined voices

The pipeline type SHALL have a named variant for every audio-generation type the pinned release defines, including Reverb, and SHALL be `#[non_exhaustive]`.

#### Scenario: Vision-only projector
- **WHEN** a caller queries the info of a vision-only projector
- **THEN** the type is `None`, `n_voices` is 0 and `model_variant` is absent

#### Scenario: Reverb type mapped
- **WHEN** the vendored `MTMD_GEN_AUDIO_TYPE_REVERB` value is converted to the pipeline type
- **THEN** the result is `MtmdGenAudioType::Reverb`, not `Unknown`

#### Scenario: Exhaustive match needs a wildcard
- **WHEN** downstream code matches on `MtmdGenAudioType` without a wildcard arm
- **THEN** it fails to compile

## ADDED Requirements

### Requirement: Helper decoding options
Building a bitmap from a file or buffer SHALL accept caller options. One option selects windowed-sinc audio resampling instead of the default linear resampling. With no options given, the bitmap constructors SHALL use upstream's defaults.

#### Scenario: Default options match the plain constructors
- **WHEN** a caller builds a bitmap from the same WAV buffer with `from_buffer` and with `from_buffer_with_options` and default options
- **THEN** both bitmaps have the same sample count

#### Scenario: Sinc resampling selected
- **WHEN** a caller builds a bitmap from a 2 s, 48 kHz WAV buffer with sinc resampling enabled, using an audio projector
- **THEN** the bitmap is created, and its sample count is within ±64 of 2 s at the projector's input rate

#### Scenario: Options with a NUL path
- **WHEN** a caller passes a path containing NUL to `from_file_with_options`
- **THEN** it returns the same C-string error as `from_file`

### Requirement: Documented image formats
The bitmap constructors' documentation SHALL list the image formats that the pinned release decodes without external tools: jpg, png, gif, bmp, tga and pnm. It SHALL state that webp and video need ffmpeg support, which this crate does not build.

#### Scenario: PNM buffer accepted
- **WHEN** a caller builds a bitmap from a small binary PNM (P6) image buffer, using a vision projector
- **THEN** the bitmap is created with the image's width and height
