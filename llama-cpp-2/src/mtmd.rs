//! Safe wrapper around multimodal (MTMD) functionality in llama.cpp.
//!
//! This module provides Rust bindings for llama.cpp's multimodal support,
//! allowing processing of text, image, and audio inputs through a unified interface.
//!
//! # Warning
//! This API is experimental and subject to breaking changes.
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::slice;

use crate::context::LlamaContext;
use crate::model::LlamaModel;
use crate::ptr::Ptr;
use crate::token::LlamaToken;

/// Input chunk types for multimodal data
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::MtmdInputChunkType;
///
/// let text_chunk = MtmdInputChunkType::Text;
/// let image_chunk = MtmdInputChunkType::Image;
/// let audio_chunk = MtmdInputChunkType::Audio;
///
/// assert_eq!(text_chunk, MtmdInputChunkType::Text);
/// assert_eq!(text_chunk, llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_TEXT.into());
/// assert_ne!(text_chunk, image_chunk);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MtmdInputChunkType {
    /// Text input chunk
    Text = llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_TEXT as _,
    /// Image input chunk
    Image = llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_IMAGE as _,
    /// Audio input chunk
    Audio = llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_AUDIO as _,
}

impl From<llama_cpp_sys_2::mtmd_input_chunk_type> for MtmdInputChunkType {
    fn from(chunk_type: llama_cpp_sys_2::mtmd_input_chunk_type) -> Self {
        match chunk_type {
            llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_TEXT => MtmdInputChunkType::Text,
            llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_IMAGE => MtmdInputChunkType::Image,
            llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_AUDIO => MtmdInputChunkType::Audio,
            _ => panic!("Unknown MTMD input chunk type: {chunk_type}"),
        }
    }
}

/// Configuration parameters for MTMD context
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::{MtmdContextParams, mtmd_default_marker};
/// use std::ffi::CString;
///
/// let params = MtmdContextParams {
///     use_gpu: false,
///     print_timings: true,
///     n_threads: 4,
///     media_marker: CString::new(mtmd_default_marker()).unwrap(),
///     image_min_tokens: -1,
///     image_max_tokens: -1,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct MtmdContextParams {
    /// Whether to use GPU acceleration
    pub use_gpu: bool,
    /// Whether to print timing information
    pub print_timings: bool,
    /// Number of threads to use for processing
    pub n_threads: i32,
    /// Media marker string used to identify media positions in text
    pub media_marker: CString,
    /// Minimum number of tokens used to represent an image.
    /// Controls the visual token budget lower bound. Use -1 for the model default.
    /// Gemma 4 supported budgets: 70, 140, 280, 560, 1120.
    pub image_min_tokens: i32,
    /// Maximum number of tokens used to represent an image.
    /// Controls the visual token budget upper bound. Use -1 for the model default.
    /// Lower values reduce memory and compute at the cost of visual detail.
    /// Gemma 4 supported budgets: 70, 140, 280, 560, 1120.
    pub image_max_tokens: i32,
}

impl Default for MtmdContextParams {
    fn default() -> Self {
        unsafe { llama_cpp_sys_2::mtmd_context_params_default() }.into()
    }
}

impl From<&MtmdContextParams> for llama_cpp_sys_2::mtmd_context_params {
    fn from(params: &MtmdContextParams) -> Self {
        let mut context = unsafe { llama_cpp_sys_2::mtmd_context_params_default() };
        let MtmdContextParams {
            use_gpu,
            print_timings,
            n_threads,
            media_marker,
            image_min_tokens,
            image_max_tokens,
        } = params;

        context.use_gpu = *use_gpu;
        context.print_timings = *print_timings;
        context.n_threads = *n_threads;
        context.media_marker = media_marker.as_ptr();
        context.image_min_tokens = *image_min_tokens;
        context.image_max_tokens = *image_max_tokens;

        context
    }
}

impl From<llama_cpp_sys_2::mtmd_context_params> for MtmdContextParams {
    fn from(params: llama_cpp_sys_2::mtmd_context_params) -> Self {
        Self {
            use_gpu: params.use_gpu,
            print_timings: params.print_timings,
            n_threads: params.n_threads,
            media_marker: unsafe { CStr::from_ptr(params.media_marker) }.to_owned(),
            image_min_tokens: params.image_min_tokens,
            image_max_tokens: params.image_max_tokens,
        }
    }
}

/// Text input configuration
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::MtmdInputText;
///
/// let input = MtmdInputText {
///     text: "Describe this image.".to_string(),
///     add_special: true,
///     parse_special: true,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct MtmdInputText {
    /// The input text string
    pub text: String,
    /// Whether to add special tokens
    pub add_special: bool,
    /// Whether to parse special tokens
    pub parse_special: bool,
}

/// Safe wrapper around `mtmd_context`.
///
/// This represents an initialized multimodal context that can process
/// text, images, and audio through llama.cpp's multimodal interface.
#[derive(Debug)]
pub struct MtmdContext {
    context: Ptr<llama_cpp_sys_2::mtmd_context>,
}

// SAFETY: `mtmd_context` tokenization is thread safe.
//
// Note that evaluation and encoding is not thread-safe, but we ensure this
// doesn't happen on multiple threads by making those methods take `&mut`.
unsafe impl Send for MtmdContext {}
// SAFETY: Same as above.
// Unlike `LlamaContext`, this context doesn't need to synchronize at various
// points, so there's no danger there.
unsafe impl Sync for MtmdContext {}

impl MtmdContext {
    /// Initialize MTMD context from a multimodal projection file.
    ///
    /// # Arguments
    ///
    /// * `mmproj_path` - Path to the multimodal projection file
    /// * `text_model` - Reference to the text model
    /// * `params` - Configuration parameters for the MTMD context
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdContext)` on success, or `Err(MtmdInitError)` on failure.
    ///
    /// # Errors
    ///
    /// This function will return an error if:
    /// - The path cannot be converted to a C string
    /// - The underlying C function returns null (indicating initialization failure)
    pub fn init_from_file(
        mmproj_path: &str,
        text_model: &LlamaModel,
        params: &MtmdContextParams,
    ) -> Result<Self, MtmdInitError> {
        let path_cstr = CString::new(mmproj_path)?;
        let ctx_params = llama_cpp_sys_2::mtmd_context_params::from(params);

        let context = unsafe {
            llama_cpp_sys_2::mtmd_init_from_file(
                path_cstr.as_ptr(),
                text_model.model.as_ptr(),
                ctx_params,
            )
        };

        let context = Ptr::new(context).ok_or(MtmdInitError::NullResult)?;
        Ok(Self { context })
    }

    /// Check whether non-causal attention mask is needed before decoding.
    #[must_use]
    pub fn decode_use_non_causal(&self) -> bool {
        unsafe {
            llama_cpp_sys_2::mtmd_decode_use_non_causal(self.context.as_ptr(), std::ptr::null())
        }
    }

    /// Check whether the current model uses M-RoPE for decoding.
    ///
    /// M-RoPE (Multimodal Rotary Position Embedding) affects how positions
    /// are calculated for multimodal inputs.
    #[must_use]
    pub fn decode_use_mrope(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_decode_use_mrope(self.context.as_ptr()) }
    }

    /// Check whether the current model supports vision input.
    #[must_use]
    pub fn support_vision(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_support_vision(self.context.as_ptr()) }
    }

    /// Check whether the current model supports audio input.
    #[must_use]
    pub fn support_audio(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_support_audio(self.context.as_ptr()) }
    }

    /// Get audio sample rate in Hz (e.g., 16000 for Whisper).
    /// Returns None if audio is not supported.
    #[must_use]
    pub fn get_audio_sample_rate(&self) -> Option<u32> {
        let rate = unsafe { llama_cpp_sys_2::mtmd_get_audio_sample_rate(self.context.as_ptr()) };
        (rate > 0).then_some(rate.unsigned_abs())
    }

    /// Backward-compatible alias for the audio sample rate getter.
    #[must_use]
    pub fn get_audio_bitrate(&self) -> Option<u32> {
        self.get_audio_sample_rate()
    }

    /// Tokenize input text and bitmaps into chunks.
    ///
    /// The input text must contain media markers (default: `<__media__>`) that will be
    /// replaced with the corresponding bitmap data from the `bitmaps` array.
    /// The number of bitmaps must equal the number of markers in the text.
    ///
    /// # Arguments
    ///
    /// * `text` - Text input configuration containing the text and tokenization options
    /// * `bitmaps` - Array of bitmaps (images/audio) to replace markers with
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdInputChunks)` containing the tokenized chunks on success.
    ///
    /// # Errors
    ///
    /// * `BitmapCountMismatch` - Number of bitmaps doesn't match number of markers
    /// * `ImagePreprocessingError` - Error occurred during image preprocessing
    /// * `UnknownError` - Other tokenization error occurred
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use llama_cpp_2::mtmd::*;
    /// # fn example(ctx: &MtmdContext, bitmap: &MtmdBitmap) -> Result<(), Box<dyn std::error::Error>> {
    /// let text = MtmdInputText {
    ///     text: "Here is an image: <__media__>\nDescribe it.".to_string(),
    ///     add_special: true,
    ///     parse_special: true,
    /// };
    /// let chunks = ctx.tokenize(text, &[bitmap])?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn tokenize(
        &self,
        text: MtmdInputText,
        bitmaps: &[&MtmdBitmap],
    ) -> Result<MtmdInputChunks, MtmdTokenizeError> {
        let mut chunks = MtmdInputChunks::new();
        let text_cstring = CString::new(text.text)?;
        let input_text = llama_cpp_sys_2::mtmd_input_text {
            text: text_cstring.as_ptr(),
            text_len: text_cstring.as_bytes().len(),
            add_special: text.add_special,
            parse_special: text.parse_special,
        };

        // Create bitmap pointers
        let bitmap_ptrs: Vec<*const llama_cpp_sys_2::mtmd_bitmap> =
            bitmaps.iter().map(|b| b.bitmap.as_ptr()).collect();

        let result = unsafe {
            llama_cpp_sys_2::mtmd_tokenize(
                self.context.as_ptr(),
                chunks.chunks.as_mut_ptr(),
                &raw const input_text,
                bitmap_ptrs.as_ptr().cast_mut(),
                bitmaps.len(),
            )
        };

        match result {
            0 => Ok(chunks),
            1 => Err(MtmdTokenizeError::BitmapCountMismatch),
            2 => Err(MtmdTokenizeError::ImagePreprocessingError),
            _ => Err(MtmdTokenizeError::UnknownError(result)),
        }
    }

    /// Encode a chunk for image/audio processing.
    ///
    /// This function processes image or audio chunks by encoding them into
    /// embeddings that can be used by the language model. The embeddings
    /// can be retrieved using `get_output_embeddings()`.
    ///
    /// # Arguments
    ///
    /// * `chunk` - The input chunk to encode (should be image or audio type)
    ///
    /// # Returns
    ///
    /// Returns `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// Returns `MtmdEncodeError::EncodeFailure` if encoding fails.
    pub fn encode_chunk(&mut self, chunk: &MtmdInputChunk<'_>) -> Result<(), MtmdEncodeError> {
        let result = unsafe {
            llama_cpp_sys_2::mtmd_encode_chunk(self.context.as_mut_ptr(), chunk.chunk.as_ptr())
        };

        if result == 0 {
            Ok(())
        } else {
            Err(MtmdEncodeError::EncodeFailure(result))
        }
    }
}

impl Drop for MtmdContext {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_free(self.context.as_mut_ptr()) }
    }
}

/// Options for decoding media files and buffers into bitmaps.
///
/// Start from [`Default`], which matches what [`MtmdBitmap::from_file`] and
/// [`MtmdBitmap::from_buffer`] use. Video parameters keep upstream's defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MtmdHelperOptions {
    /// Use sinc resampling instead of the default when audio is resampled to the projector's
    /// sample rate.
    pub audio_resample_sinc: bool,
}

impl MtmdHelperOptions {
    /// Chooses sinc resampling for audio.
    #[must_use]
    pub fn with_audio_resample_sinc(mut self, on: bool) -> Self {
        self.audio_resample_sinc = on;
        self
    }

    /// Starts from upstream's defaults and overrides only the fields exposed here.
    pub(crate) fn to_raw(self) -> llama_cpp_sys_2::mtmd_helper_init_opt {
        let mut raw = unsafe { llama_cpp_sys_2::mtmd_helper_init_opt_default() };
        raw.audio_resample_sinc = self.audio_resample_sinc;
        raw
    }
}

/// Safe wrapper around `mtmd_bitmap`.
///
/// Represents bitmap data for images or audio that can be processed
/// by the multimodal system. For images, data is stored in RGB format.
/// For audio, data is stored as PCM F32 samples.
#[derive(Debug)]
pub struct MtmdBitmap {
    bitmap: Ptr<llama_cpp_sys_2::mtmd_bitmap>,
}

// SAFETY: `mtmd_bitmap` is thread safe.
unsafe impl Send for MtmdBitmap {}
// SAFETY: Same as above.
unsafe impl Sync for MtmdBitmap {}

impl MtmdBitmap {
    /// Create a bitmap from image data in RGB format.
    ///
    /// # Arguments
    ///
    /// * `nx` - Width of the image in pixels
    /// * `ny` - Height of the image in pixels
    /// * `data` - Image data in RGBRGBRGB... format (must be exactly `nx * ny * 3` bytes)
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `InvalidDataSize` - Data length doesn't match `nx * ny * 3`
    /// * `NullResult` - Underlying C function returned null
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdBitmap;
    ///
    /// // Create a 2x2 red image
    /// let red_pixel = [255, 0, 0]; // RGB values for red
    /// let image_data = red_pixel.repeat(4); // 2x2 = 4 pixels
    ///
    /// let bitmap = MtmdBitmap::from_image_data(2, 2, &image_data);
    /// assert!(bitmap.is_ok());
    /// ```
    pub fn from_image_data(nx: u32, ny: u32, data: &[u8]) -> Result<Self, MtmdBitmapError> {
        if data.len() != (nx * ny * 3) as usize {
            return Err(MtmdBitmapError::InvalidDataSize);
        }

        let bitmap = unsafe { llama_cpp_sys_2::mtmd_bitmap_init(nx, ny, data.as_ptr()) };

        let bitmap = Ptr::new(bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Create a bitmap from audio data in PCM F32 format.
    ///
    /// # Arguments
    ///
    /// * `data` - Audio samples as 32-bit floating point values
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `NullResult` - Underlying C function returned null
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdBitmap;
    ///
    /// // Create a simple sine wave audio sample
    /// let audio_data: Vec<f32> = (0..100)
    ///     .map(|i| (i as f32 * 0.1).sin())
    ///     .collect();
    ///
    /// let bitmap = MtmdBitmap::from_audio_data(&audio_data);
    /// // Note: This will likely fail without proper MTMD context setup
    /// ```
    pub fn from_audio_data(data: &[f32]) -> Result<Self, MtmdBitmapError> {
        let bitmap =
            unsafe { llama_cpp_sys_2::mtmd_bitmap_init_from_audio(data.len(), data.as_ptr()) };

        let bitmap = Ptr::new(bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Create a bitmap from a file.
    ///
    /// Supported formats:
    /// - Images: jpg, png, gif, bmp, tga and pnm, decoded by Wuffs. webp and video need ffmpeg,
    ///   which this crate does not build.
    /// - Audio: formats supported by miniaudio (wav, mp3, flac)
    ///
    /// Audio files are auto-detected based on magic bytes.
    ///
    /// # Arguments
    ///
    /// * `ctx` - MTMD context for processing
    /// * `path` - Path to the image or audio file
    /// * `placeholder` - If `true`, build a data-less bitmap (dimensions/length only, with no
    ///   decoded pixels or audio samples) — useful for counting tokens without loading the media.
    ///   If `false`, decode and load the actual data.
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `CStringError` - Path contains null bytes
    /// * `NullResult` - File could not be loaded or processed
    ///
    /// This function is thread-safe. It is [`Self::from_file_with_options`] with the default
    /// options.
    pub fn from_file(
        ctx: &MtmdContext,
        path: &str,
        placeholder: bool,
    ) -> Result<Self, MtmdBitmapError> {
        Self::from_file_with_options(ctx, path, placeholder, MtmdHelperOptions::default())
    }

    /// Like [`Self::from_file`], with explicit [`MtmdHelperOptions`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_file`].
    pub fn from_file_with_options(
        ctx: &MtmdContext,
        path: &str,
        placeholder: bool,
        options: MtmdHelperOptions,
    ) -> Result<Self, MtmdBitmapError> {
        let path_cstr = CString::new(path)?;
        // This helper returns a wrapper struct (bitmap + an optional video decoding context).
        // `video_ctx` is only set when MTMD_VIDEO is enabled at compile time; this crate does
        // not build with it on, so it is always null here and only the bitmap matters.
        let wrapper = unsafe {
            llama_cpp_sys_2::mtmd_helper_bitmap_init_from_file(
                ctx.context.as_ptr(),
                path_cstr.as_ptr(),
                placeholder,
                options.to_raw(),
            )
        };

        let bitmap = Ptr::new(wrapper.bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Create a bitmap from a buffer containing file data.
    ///
    /// Supported formats:
    /// - Images: jpg, png, gif, bmp, tga and pnm, decoded by Wuffs. webp and video need ffmpeg,
    ///   which this crate does not build.
    /// - Audio: formats supported by miniaudio (wav, mp3, flac)
    ///
    /// Audio files are auto-detected based on magic bytes.
    ///
    /// # Arguments
    ///
    /// * `ctx` - MTMD context for processing
    /// * `data` - Buffer containing the file data
    /// * `placeholder` - If `true`, build a data-less bitmap (dimensions/length only, with no
    ///   decoded pixels or audio samples) — useful for counting tokens without loading the media.
    ///   If `false`, decode and load the actual data.
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `NullResult` - Buffer could not be processed
    ///
    /// This function is thread-safe. It is [`Self::from_buffer_with_options`] with the default
    /// options.
    pub fn from_buffer(
        ctx: &MtmdContext,
        data: &[u8],
        placeholder: bool,
    ) -> Result<Self, MtmdBitmapError> {
        Self::from_buffer_with_options(ctx, data, placeholder, MtmdHelperOptions::default())
    }

    /// Like [`Self::from_buffer`], with explicit [`MtmdHelperOptions`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_buffer`].
    pub fn from_buffer_with_options(
        ctx: &MtmdContext,
        data: &[u8],
        placeholder: bool,
        options: MtmdHelperOptions,
    ) -> Result<Self, MtmdBitmapError> {
        // See the comment in `from_file_with_options`: `video_ctx` is always null here.
        let wrapper = unsafe {
            llama_cpp_sys_2::mtmd_helper_bitmap_init_from_buf(
                ctx.context.as_ptr(),
                data.as_ptr(),
                data.len(),
                placeholder,
                options.to_raw(),
            )
        };

        let bitmap = Ptr::new(wrapper.bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Get bitmap width in pixels.
    #[must_use]
    pub fn nx(&self) -> u32 {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_get_nx(self.bitmap.as_ptr()) }
    }

    /// Get bitmap height in pixels.
    #[must_use]
    pub fn ny(&self) -> u32 {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_get_ny(self.bitmap.as_ptr()) }
    }

    /// Get bitmap data as a byte slice.
    ///
    /// For images: RGB format with length `nx * ny * 3`
    /// For audio: PCM F32 format with length `n_samples * 4`
    #[must_use]
    pub fn data(&self) -> &[u8] {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_bitmap_get_data(self.bitmap.as_ptr()) };
        let len = unsafe { llama_cpp_sys_2::mtmd_bitmap_get_n_bytes(self.bitmap.as_ptr()) };
        unsafe { slice::from_raw_parts(ptr, len) }
    }

    /// Check if this bitmap contains audio data (vs image data).
    #[must_use]
    pub fn is_audio(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_is_audio(self.bitmap.as_ptr()) }
    }

    /// Check if this bitmap contains voice data.
    #[must_use]
    pub fn is_voice(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_is_voice(self.bitmap.as_ptr()) }
    }

    /// Get the bitmap's optional ID string.
    ///
    /// Bitmap ID is useful for KV cache tracking and can e.g. be calculated
    /// based on a hash of the bitmap data.
    #[must_use]
    pub fn id(&self) -> Option<String> {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_bitmap_get_id(self.bitmap.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            let id = unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            Some(id)
        }
    }

    /// Set the bitmap's ID string.
    ///
    /// Bitmap ID is useful for KV cache tracking and can e.g. be calculated
    /// based on a hash of the bitmap data.
    ///
    /// # Arguments
    ///
    /// * `id` - The ID string to set
    ///
    /// # Errors
    ///
    /// Returns an error if the ID string contains null bytes.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use llama_cpp_2::mtmd::MtmdBitmap;
    /// # fn example(bitmap: &mut MtmdBitmap) -> Result<(), Box<dyn std::error::Error>> {
    /// bitmap.set_id("image_001")?;
    /// assert_eq!(bitmap.id(), Some("image_001".to_string()));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_id(&mut self, id: &str) -> Result<(), std::ffi::NulError> {
        let id_cstr = CString::new(id)?;
        unsafe {
            llama_cpp_sys_2::mtmd_bitmap_set_id(self.bitmap.as_mut_ptr(), id_cstr.as_ptr());
        }
        Ok(())
    }

    /// Attach a transcript to the bitmap.
    ///
    /// Speaker-cloning models use the transcript of a reference audio clip. Setting a
    /// transcript replaces the previous one.
    ///
    /// # Errors
    ///
    /// Returns an error if `transcript` contains a NUL byte. The bitmap, including any
    /// transcript set earlier, is unchanged in that case.
    ///
    /// # Examples
    ///
    /// ```
    /// # use llama_cpp_2::mtmd::MtmdBitmap;
    /// # fn example() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut reference = MtmdBitmap::from_audio_data(&[0.0; 1600])?;
    /// reference.set_transcript("hello world")?;
    /// assert!(reference.set_transcript("bad\0text").is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_transcript(&mut self, transcript: &str) -> Result<(), std::ffi::NulError> {
        let transcript = CString::new(transcript)?;
        unsafe {
            llama_cpp_sys_2::mtmd_bitmap_set_transcript(
                self.bitmap.as_mut_ptr(),
                transcript.as_ptr(),
            );
        }
        Ok(())
    }
}

impl Drop for MtmdBitmap {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_free(self.bitmap.as_mut_ptr()) }
    }
}

/// Safe wrapper around `mtmd_input_chunks`.
///
/// This is a collection of input chunks created from tokenizing text and media.
/// The chunks represent the tokenized input that can be processed by the model,
/// with text chunks containing tokens and media chunks containing embeddings.
#[derive(Debug)]
pub struct MtmdInputChunks {
    chunks: Ptr<llama_cpp_sys_2::mtmd_input_chunks>,
}

// SAFETY: `mtmd_input_chunks` is thread-safe, it's just a list of chunks.
unsafe impl Send for MtmdInputChunks {}
// SAFETY: Same as above.
unsafe impl Sync for MtmdInputChunks {}

impl Default for MtmdInputChunks {
    fn default() -> Self {
        Self::new()
    }
}

impl MtmdInputChunks {
    /// Create a new empty input chunks collection
    /// # Panics
    /// This function will panic if the underlying llama.cpp function returns null,
    /// which should not happen.
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdInputChunks;
    ///
    /// let chunks = MtmdInputChunks::new();
    /// assert_eq!(chunks.len(), 0);
    /// assert!(chunks.is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        let chunks = unsafe { llama_cpp_sys_2::mtmd_input_chunks_init() };
        let chunks = Ptr::new(chunks).unwrap();
        Self { chunks }
    }

    /// Get the number of chunks
    #[must_use]
    pub fn len(&self) -> usize {
        unsafe { llama_cpp_sys_2::mtmd_input_chunks_size(self.chunks.as_ptr()) }
    }

    /// Check if chunks collection is empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get a chunk by index.
    ///
    /// The returned chunk borrows from this collection. Dropping the collection
    /// while a borrowed chunk is still in use is a compile error. Use
    /// [`MtmdInputChunk::copy`] if you need a chunk that outlives the collection.
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdInputChunks;
    ///
    /// let chunks = MtmdInputChunks::new();
    /// assert!(chunks.get(0).is_none());
    /// ```
    ///
    /// ```compile_fail
    /// use llama_cpp_2::mtmd::MtmdInputChunks;
    ///
    /// let chunks = MtmdInputChunks::new();
    /// let chunk = chunks.get(0);
    /// drop(chunks);
    /// let _ = chunk;
    /// ```
    #[must_use]
    pub fn get(&self, index: usize) -> Option<MtmdInputChunk<'_>> {
        if index >= self.len() {
            return None;
        }

        let chunk_ptr =
            unsafe { llama_cpp_sys_2::mtmd_input_chunks_get(self.chunks.as_ptr(), index) };

        // Note: We don't own this chunk, it's owned by the chunks collection
        Ptr::new(chunk_ptr.cast_mut()).map(|ptr| MtmdInputChunk {
            chunk: ptr,
            owned: false,
            phantom: PhantomData,
        })
    }

    /// Get total number of tokens across all chunks.
    ///
    /// This is useful for keeping track of KV cache size.
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        unsafe { llama_cpp_sys_2::mtmd_helper_get_n_tokens(self.chunks.as_ptr()) }
    }

    /// Get total position count across all chunks.
    ///
    /// This is useful to keep track of `n_past`. Normally `n_pos` equals `n_tokens`,
    /// but for M-RoPE it is different.
    #[must_use]
    pub fn total_positions(&self) -> i32 {
        unsafe { llama_cpp_sys_2::mtmd_helper_get_n_pos(self.chunks.as_ptr()) }
    }

    /// Evaluate chunks using the multimodal context and LLAMA context.
    ///
    /// This helper function automatically:
    /// 1. Runs `llama_process()` (decode) on text chunks
    /// 2. Runs `mtmd_encode()` on image chunks, then `mtmd_get_output_embd()` and then `llama_process()` (decode)
    ///
    /// If any of the `mtmd_encode()` or `llama_process()` calls return non-zero, the function
    /// stops and forwards the error.
    ///
    /// # Arguments
    ///
    /// * `mtmd_ctx` - The multimodal context
    /// * `llama_ctx` - The LLAMA context
    /// * `n_past` - Current position in the sequence
    /// * `seq_id` - Sequence ID for the batch
    /// * `n_batch` - Batch size for processing
    /// * `logits_last` - Whether to compute logits for the last token only
    ///
    /// # Returns
    ///
    /// Returns the new `n_past` value on success.
    ///
    /// # Errors
    ///
    /// Returns `MtmdEvalError::EvalFailure` if any encoding or decoding operation fails.
    ///
    /// This function is NOT thread-safe.
    pub fn eval_chunks(
        &self,
        mtmd_ctx: &mut MtmdContext,
        llama_ctx: &mut LlamaContext,
        n_past: llama_cpp_sys_2::llama_pos,
        seq_id: llama_cpp_sys_2::llama_seq_id,
        n_batch: i32,
        logits_last: bool,
    ) -> Result<llama_cpp_sys_2::llama_pos, MtmdEvalError> {
        let mut new_n_past: llama_cpp_sys_2::llama_pos = 0;

        let result = unsafe {
            llama_cpp_sys_2::mtmd_helper_eval_chunks(
                mtmd_ctx.context.as_mut_ptr(),
                llama_ctx.context.as_mut_ptr(),
                self.chunks.as_ptr(),
                n_past,
                seq_id,
                n_batch,
                logits_last,
                &raw mut new_n_past,
            )
        };

        if result == 0 {
            Ok(new_n_past)
        } else {
            Err(MtmdEvalError::EvalFailure(result))
        }
    }
}

impl Drop for MtmdInputChunks {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_input_chunks_free(self.chunks.as_mut_ptr()) }
    }
}

/// Safe wrapper around `mtmd_input_chunk`.
///
/// Represents a single chunk of input data, which can be either text tokens,
/// image tokens, or audio tokens. The chunk type determines what kind of
/// data and operations are available.
///
/// `'a` is the lifetime of the [`MtmdInputChunks`] this chunk was borrowed
/// from via [`MtmdInputChunks::get`]. [`MtmdInputChunk::copy`] returns an
/// owned chunk with a `'static` lifetime that is freed independently.
#[derive(Debug)]
pub struct MtmdInputChunk<'a> {
    chunk: Ptr<llama_cpp_sys_2::mtmd_input_chunk>,
    owned: bool,
    phantom: PhantomData<&'a MtmdInputChunks>,
}

// SAFETY: `mtmd_input_chunks` is thread-safe, it's POD.
unsafe impl Send for MtmdInputChunk<'_> {}
// SAFETY: Same as above.
unsafe impl Sync for MtmdInputChunk<'_> {}

impl MtmdInputChunk<'_> {
    /// Get the type of this chunk
    #[must_use]
    pub fn chunk_type(&self) -> MtmdInputChunkType {
        let chunk_type = unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_type(self.chunk.as_ptr()) };
        MtmdInputChunkType::from(chunk_type)
    }

    /// Get text tokens from this chunk.
    ///
    /// Only valid for text chunks. Returns `None` for image or audio chunks.
    ///
    /// # Returns
    ///
    /// Returns `Some(&[LlamaToken])` for text chunks, `None` otherwise.
    #[must_use]
    pub fn text_tokens(&self) -> Option<&[LlamaToken]> {
        if self.chunk_type() != MtmdInputChunkType::Text {
            return None;
        }

        let mut n_tokens = 0usize;
        let tokens_ptr = unsafe {
            llama_cpp_sys_2::mtmd_input_chunk_get_tokens_text(
                self.chunk.as_ptr(),
                &raw mut n_tokens,
            )
        };

        if tokens_ptr.is_null() || n_tokens == 0 {
            None
        } else {
            unsafe {
                Some(slice::from_raw_parts(
                    tokens_ptr.cast::<LlamaToken>(),
                    n_tokens,
                ))
            }
        }
    }

    /// Get the number of tokens in this chunk
    #[must_use]
    pub fn n_tokens(&self) -> usize {
        unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_n_tokens(self.chunk.as_ptr()) }
    }

    /// Get the number of positions in this chunk.
    ///
    /// Returns the number of temporal positions (always 1 for M-RoPE, `n_tokens` otherwise).
    #[must_use]
    pub fn n_positions(&self) -> i32 {
        unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_n_pos(self.chunk.as_ptr()) }
    }

    /// Get chunk ID if available.
    ///
    /// Returns `None` for text chunks, may return an ID for image/audio chunks.
    #[must_use]
    pub fn id(&self) -> Option<String> {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_id(self.chunk.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
                .into()
        }
    }

    /// Create a copy of this chunk that you own.
    ///
    /// This is useful if you want to use custom logic to handle the chunk
    /// (e.g., KV cache management) by moving the chunk ownership to your own code.
    /// Remember to ensure the copied chunk is properly freed when you're done with it.
    ///
    /// The copy does not borrow from the original collection, so it can
    /// outlive the [`MtmdInputChunks`] this chunk was taken from.
    ///
    /// # Returns
    ///
    /// Returns an owned copy of the chunk.
    ///
    /// # Errors
    ///
    /// Returns `MtmdInputChunkError::NullResult` if copying fails.
    pub fn copy(&self) -> Result<MtmdInputChunk<'static>, MtmdInputChunkError> {
        let chunk = unsafe { llama_cpp_sys_2::mtmd_input_chunk_copy(self.chunk.as_ptr()) };
        let chunk = Ptr::new(chunk).ok_or(MtmdInputChunkError::NullResult)?;
        Ok(MtmdInputChunk {
            chunk,
            owned: true,
            phantom: PhantomData,
        })
    }
}

impl Drop for MtmdInputChunk<'_> {
    fn drop(&mut self) {
        if self.owned {
            unsafe { llama_cpp_sys_2::mtmd_input_chunk_free(self.chunk.as_mut_ptr()) }
        }
    }
}

/// Get the default media marker string.
///
/// Returns the default marker used to identify media positions in text
/// (typically `"<__media__>"`). This marker should be used in your input text
/// to indicate where media content should be inserted.
///
/// # Returns
///
/// Returns the default media marker as a string slice.
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::mtmd_default_marker;
///
/// let marker = mtmd_default_marker();
/// assert!(!marker.is_empty());
///
/// let text = format!("Describe this image: {}", marker);
/// assert!(text.contains(marker));
/// ```
#[must_use]
pub fn mtmd_default_marker() -> &'static str {
    unsafe {
        let c_str = llama_cpp_sys_2::mtmd_default_marker();
        CStr::from_ptr(c_str).to_str().unwrap_or("<__media__>")
    }
}

// Error types
/// Errors that can occur when initializing MTMD context
#[derive(thiserror::Error, Debug)]
pub enum MtmdInitError {
    /// Failed to create `CString` from input
    #[error("Failed to create CString: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// MTMD context initialization returned null
    #[error("MTMD context initialization returned null")]
    NullResult,
}

/// Errors that can occur when working with MTMD bitmaps
#[derive(thiserror::Error, Debug)]
pub enum MtmdBitmapError {
    /// Failed to create `CString` from input
    #[error("Failed to create CString: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// Invalid data size for bitmap
    #[error("Invalid data size for bitmap")]
    InvalidDataSize,
    /// Bitmap creation returned null
    #[error("Bitmap creation returned null")]
    NullResult,
}

/// Errors that can occur when working with MTMD input chunks collections
#[derive(thiserror::Error, Debug)]
pub enum MtmdInputChunksError {
    /// Input chunks creation returned null
    #[error("Input chunks creation returned null")]
    NullResult,
}

/// Errors that can occur when working with individual MTMD input chunks
#[derive(thiserror::Error, Debug)]
pub enum MtmdInputChunkError {
    /// Input chunk operation returned null
    #[error("Input chunk operation returned null")]
    NullResult,
}

/// Errors that can occur during tokenization
#[derive(thiserror::Error, Debug)]
pub enum MtmdTokenizeError {
    /// Number of bitmaps does not match number of markers in text
    #[error("Number of bitmaps does not match number of markers")]
    BitmapCountMismatch,
    /// Image preprocessing error occurred
    #[error("Image preprocessing error")]
    ImagePreprocessingError,
    /// Text contains characters that cannot be converted to C string
    #[error("Failed to create CString from text: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// Unknown error occurred during tokenization
    #[error("Unknown error: {0}")]
    UnknownError(i32),
}

/// Errors that can occur during encoding
#[derive(thiserror::Error, Debug)]
pub enum MtmdEncodeError {
    /// Encode operation failed
    #[error("Encode failed with code: {0}")]
    EncodeFailure(i32),
}

/// Errors that can occur during evaluation
#[derive(thiserror::Error, Debug)]
pub enum MtmdEvalError {
    /// Evaluation operation failed
    #[error("Eval failed with code: {0}")]
    EvalFailure(i32),
}

// ---------------------------------------------------------------------------------------------
// Standalone helpers: resampler, media metadata, audio-generation introspection
// ---------------------------------------------------------------------------------------------

/// Errors from [`MtmdResampler`].
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtmdResampleError {
    /// A sample rate was zero or negative, or llama.cpp refused the pair of rates.
    #[error("invalid sample rates: {rate_in} Hz -> {rate_out} Hz")]
    InvalidRate {
        /// The requested input rate.
        rate_in: i32,
        /// The requested output rate.
        rate_out: i32,
    },
    /// llama.cpp reported an error while resampling.
    #[error("resampling failed with code {0}")]
    ProcessFailed(i64),
}

/// A streaming resampler for mono 32-bit float PCM audio.
///
/// The resampler keeps state between calls, so a stream can be fed in chunks. When the input
/// and output rates are equal the samples pass through unchanged.
///
/// An output slice is only valid until the next call on the same resampler, and while the input
/// slice is alive (in passthrough mode the output *is* the input). Both limits are enforced by
/// the borrow checker:
///
/// ```compile_fail,E0499
/// # use llama_cpp_2::mtmd::MtmdResampler;
/// let mut resampler = MtmdResampler::new(48_000, 16_000).unwrap();
/// let input = [0.0_f32; 480];
/// let first = resampler.process(&input).unwrap();
/// let _second = resampler.process(&input).unwrap();
/// println!("{}", first.len());
/// ```
#[derive(Debug)]
pub struct MtmdResampler {
    resampler: Ptr<llama_cpp_sys_2::mtmd_helper_resampler>,
}

// SAFETY: the resampler is not tied to a thread, but it has internal state that is updated by
// every call, so it must not be used from two threads at once (not `Sync`).
unsafe impl Send for MtmdResampler {}

impl MtmdResampler {
    /// Creates a resampler from `rate_in` Hz to `rate_out` Hz.
    ///
    /// # Errors
    ///
    /// Returns [`MtmdResampleError::InvalidRate`] if a rate is zero or negative.
    pub fn new(rate_in: i32, rate_out: i32) -> Result<Self, MtmdResampleError> {
        let invalid = MtmdResampleError::InvalidRate { rate_in, rate_out };
        if rate_in <= 0 || rate_out <= 0 {
            return Err(invalid);
        }
        let raw = unsafe { llama_cpp_sys_2::mtmd_helper_resampler_init(rate_in, rate_out) };
        let resampler = Ptr::new(raw).ok_or(invalid)?;
        Ok(Self { resampler })
    }

    /// Resamples a chunk of mono samples.
    ///
    /// Returns the output samples for this chunk, which can be empty (for example for empty
    /// input, or while the filter is filling up).
    ///
    /// # Errors
    ///
    /// Returns [`MtmdResampleError::ProcessFailed`] if llama.cpp reports an error.
    pub fn process<'s>(&'s mut self, input: &'s [f32]) -> Result<&'s [f32], MtmdResampleError> {
        let mut out: *const f32 = std::ptr::null();
        let n = unsafe {
            llama_cpp_sys_2::mtmd_helper_resampler_process(
                self.resampler.as_mut_ptr(),
                input.as_ptr(),
                input.len(),
                &raw mut out,
            )
        };
        if n < 0 {
            return Err(MtmdResampleError::ProcessFailed(n));
        }
        if n == 0 || out.is_null() {
            return Ok(&[]);
        }
        let len = usize::try_from(n).map_err(|_| MtmdResampleError::ProcessFailed(n))?;
        // SAFETY: llama.cpp reports `len` valid samples at `out`, which stay valid until the next
        // call on this resampler or, in passthrough mode, for as long as `input` lives. Both
        // are covered by the lifetime `'s`.
        Ok(unsafe { slice::from_raw_parts(out, len) })
    }
}

impl Drop for MtmdResampler {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_helper_resampler_free(self.resampler.as_mut_ptr()) }
    }
}

/// The kind of media found by [`mtmd_media_meta`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtmdMediaType {
    /// An image.
    Image,
    /// An audio clip.
    Audio,
    /// A video.
    Video,
    /// A type that this crate does not know.
    Unknown,
}

impl From<llama_cpp_sys_2::mtmd_helper_media_type> for MtmdMediaType {
    fn from(raw: llama_cpp_sys_2::mtmd_helper_media_type) -> Self {
        match raw {
            llama_cpp_sys_2::MTMD_HELPER_MEDIA_TYPE_IMAGE => Self::Image,
            llama_cpp_sys_2::MTMD_HELPER_MEDIA_TYPE_AUDIO => Self::Audio,
            llama_cpp_sys_2::MTMD_HELPER_MEDIA_TYPE_VIDEO => Self::Video,
            _ => Self::Unknown,
        }
    }
}

/// Metadata of a media buffer, read from its headers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtmdMediaMeta {
    /// What kind of media the buffer holds.
    pub media_type: MtmdMediaType,
    /// Width in pixels, for images and videos (frame size). 0 otherwise.
    pub width: u32,
    /// Height in pixels, for images and videos (frame size). 0 otherwise.
    pub height: u32,
    /// Sample rate of the source in Hz, for audio. 0 otherwise.
    pub sample_rate: u32,
    /// Duration in seconds for audio and video, `None` when unknown or not applicable.
    pub duration: Option<f32>,
    /// Number of frames for video, `None` when unknown or not applicable.
    pub n_frames: Option<u32>,
}

/// Errors from [`mtmd_media_meta`].
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtmdMediaMetaError {
    /// The bytes are not a supported image, audio or video format.
    #[error("unrecognized media format")]
    UnrecognizedFormat,
    /// llama.cpp returned an unexpected error code.
    #[error("reading media metadata failed with code {0}")]
    Failed(i32),
}

/// Reads the metadata of an in-memory media file.
///
/// Only the headers are read and nothing is decoded. Video metadata needs `ffprobe`.
///
/// # Errors
///
/// Returns [`MtmdMediaMetaError::UnrecognizedFormat`] if the bytes are not a supported format.
///
/// # Examples
///
/// ```
/// # use llama_cpp_2::mtmd::{mtmd_media_meta, MtmdMediaMetaError};
/// assert_eq!(
///     mtmd_media_meta(&[0xAB; 64]),
///     Err(MtmdMediaMetaError::UnrecognizedFormat)
/// );
/// ```
pub fn mtmd_media_meta(buf: &[u8]) -> Result<MtmdMediaMeta, MtmdMediaMetaError> {
    let mut raw = llama_cpp_sys_2::mtmd_helper_media_meta {
        type_: llama_cpp_sys_2::MTMD_HELPER_MEDIA_TYPE_UNKNOWN,
        width: 0,
        height: 0,
        sample_rate: 0,
        duration: -1.0,
        n_frames: -1,
    };
    let status = unsafe {
        llama_cpp_sys_2::mtmd_helper_get_media_meta(
            buf.as_ptr(),
            buf.len(),
            llama_cpp_sys_2::mtmd_helper_init_opt_default(),
            &raw mut raw,
        )
    };
    match status {
        0 => Ok(MtmdMediaMeta {
            media_type: MtmdMediaType::from(raw.type_),
            width: raw.width,
            height: raw.height,
            sample_rate: u32::try_from(raw.sample_rate).unwrap_or(0),
            duration: (raw.duration >= 0.0).then_some(raw.duration),
            n_frames: u32::try_from(raw.n_frames).ok(),
        }),
        1 => Err(MtmdMediaMetaError::UnrecognizedFormat),
        other => Err(MtmdMediaMetaError::Failed(other)),
    }
}

/// The audio-generation pipeline of a projector.
///
/// **Experimental:** it follows upstream's audio-generation API, which is experimental.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MtmdGenAudioType {
    /// The projector does not generate audio.
    None,
    /// Qwen3-TTS.
    Qwen3Tts,
    /// Pocket-TTS.
    PocketTts,
    /// Soprano.
    Soprano,
    /// LFM3 audio.
    Lfm3a,
    /// Chatterbox.
    Chatterbox,
    /// Drama3.
    Drama3,
    /// Zonos3.
    Zonos3,
    /// YuE2.
    Yue2,
    /// MiniMax Music3.
    MinimaxMusic3,
    /// Fish Audio S2.
    FishS2,
    /// Moshi.
    Moshi,
    /// Kokoro.
    Kokoro,
    /// Tiny-Voca.
    TinyVoca,
    /// VoxCPM2.
    Voxcpm2,
    /// Reverb.
    Reverb,
    /// A pipeline that this crate does not know.
    Unknown(u32),
}

impl From<llama_cpp_sys_2::mtmd_gen_audio_type> for MtmdGenAudioType {
    #[allow(clippy::unnecessary_cast, clippy::cast_possible_truncation)]
    fn from(raw: llama_cpp_sys_2::mtmd_gen_audio_type) -> Self {
        use llama_cpp_sys_2 as sys;
        match raw {
            sys::MTMD_GEN_AUDIO_TYPE_NONE => Self::None,
            sys::MTMD_GEN_AUDIO_TYPE_QWEN3TTS => Self::Qwen3Tts,
            sys::MTMD_GEN_AUDIO_TYPE_POCKETTTS => Self::PocketTts,
            sys::MTMD_GEN_AUDIO_TYPE_SOPRANO => Self::Soprano,
            sys::MTMD_GEN_AUDIO_TYPE_LFM3A => Self::Lfm3a,
            sys::MTMD_GEN_AUDIO_TYPE_CHATTERBOX => Self::Chatterbox,
            sys::MTMD_GEN_AUDIO_TYPE_DRAMA3 => Self::Drama3,
            sys::MTMD_GEN_AUDIO_TYPE_ZONOS3 => Self::Zonos3,
            sys::MTMD_GEN_AUDIO_TYPE_YUE2 => Self::Yue2,
            sys::MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3 => Self::MinimaxMusic3,
            sys::MTMD_GEN_AUDIO_TYPE_FISH_S2 => Self::FishS2,
            sys::MTMD_GEN_AUDIO_TYPE_MOSHI => Self::Moshi,
            sys::MTMD_GEN_AUDIO_TYPE_KOKORO => Self::Kokoro,
            sys::MTMD_GEN_AUDIO_TYPE_TINY_VOCA => Self::TinyVoca,
            sys::MTMD_GEN_AUDIO_TYPE_VOXCPM2 => Self::Voxcpm2,
            sys::MTMD_GEN_AUDIO_TYPE_REVERB => Self::Reverb,
            other => Self::Unknown(other as u32),
        }
    }
}

/// Matching on [`MtmdGenAudioType`] needs a wildcard arm, because the enum is `#[non_exhaustive]`:
///
/// ```compile_fail,E0004
/// use llama_cpp_2::mtmd::MtmdGenAudioType;
///
/// fn describe(t: MtmdGenAudioType) -> &'static str {
///     match t {
///         MtmdGenAudioType::None => "none",
///         MtmdGenAudioType::Unknown(_) => "unknown",
///     }
/// }
/// ```
#[cfg(doctest)]
mod non_exhaustive_gen_audio_type {}

/// What a projector reports about audio generation.
///
/// **Experimental:** see [`MtmdGenAudioType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtmdGenAudioInfo {
    /// The pipeline type, [`MtmdGenAudioType::None`] when audio generation is unsupported.
    pub audio_type: MtmdGenAudioType,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Number of output channels (1 = mono, 2 = stereo).
    pub n_channels: u32,
    /// Name of the weight variant. `None` when upstream reports none or an empty name.
    pub model_variant: Option<String>,
    /// Number of predefined voices.
    pub n_voices: u32,
}

/// Errors from the audio-generation helpers of [`MtmdContext`].
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum MtmdGenAudioError {
    /// A string contained a NUL byte.
    #[error("string contains a NUL byte: {0}")]
    NulError(#[from] std::ffi::NulError),
    /// The projector has no predefined voice with this name.
    #[error("no predefined voice with that name")]
    NotFound,
    /// The pronunciation is longer than the largest buffer that is tried (1 MiB).
    #[error("the pronunciation does not fit into a buffer of 1 MiB")]
    BufferTooLarge,
    /// The pronunciation is not valid UTF-8.
    #[error("the pronunciation is not valid UTF-8")]
    InvalidUtf8,
    /// llama.cpp returned an unexpected error code.
    #[error("letter-to-sound lookup failed with code {0}")]
    Failed(i32),
}

/// First buffer size for the letter-to-sound lookup.
const G2P_INITIAL_BUFFER: usize = 256;
/// Largest buffer size for the letter-to-sound lookup.
const G2P_MAX_BUFFER: usize = 1 << 20;

/// Calls `call` with a buffer that grows (doubling from 256 bytes up to 1 MiB) for as long as
/// it returns -1 ("buffer too small"). A return of 0 means "no pronunciation".
///
/// `call` gets the whole buffer, and returns the length it wrote (without the NUL).
fn call_with_growing_buffer(
    mut call: impl FnMut(&mut [u8]) -> i32,
) -> Result<Option<String>, MtmdGenAudioError> {
    let mut size = G2P_INITIAL_BUFFER;
    loop {
        let mut buf = vec![0_u8; size];
        match call(&mut buf) {
            -1 if size < G2P_MAX_BUFFER => size *= 2,
            -1 => return Err(MtmdGenAudioError::BufferTooLarge),
            0 => return Ok(None),
            n if n > 0 => {
                let len = usize::try_from(n).map_or(buf.len(), |n| n.min(buf.len()));
                let text = &buf[..len];
                let text = text.split(|&b| b == 0).next().unwrap_or(text);
                return String::from_utf8(text.to_vec())
                    .map(Some)
                    .map_err(|_| MtmdGenAudioError::InvalidUtf8);
            }
            other => return Err(MtmdGenAudioError::Failed(other)),
        }
    }
}

impl MtmdContext {
    /// The projector's audio-generation info.
    ///
    /// **Experimental:** it follows upstream's audio-generation API.
    #[must_use]
    pub fn gen_audio_info(&self) -> MtmdGenAudioInfo {
        let raw = unsafe { llama_cpp_sys_2::mtmd_gen_audio_get_info(self.context.as_ptr()) };
        let model_variant = (!raw.model_variant.is_null())
            .then(|| {
                unsafe { CStr::from_ptr(raw.model_variant) }
                    .to_string_lossy()
                    .into_owned()
            })
            .filter(|name| !name.is_empty());
        MtmdGenAudioInfo {
            audio_type: MtmdGenAudioType::from(raw.type_),
            sample_rate: u32::try_from(raw.sample_rate).unwrap_or(0),
            n_channels: u32::try_from(raw.n_channels).unwrap_or(0),
            model_variant,
            n_voices: u32::try_from(raw.n_voices).unwrap_or(0),
        }
    }

    /// The name of the predefined voice at `idx`, where index 0 is the default voice.
    ///
    /// Returns `None` when `idx` is out of range.
    ///
    /// **Experimental:** it follows upstream's audio-generation API.
    #[must_use]
    pub fn gen_audio_voice_name(&self, idx: u32) -> Option<String> {
        let idx = i32::try_from(idx).ok()?;
        let ptr = unsafe { llama_cpp_sys_2::mtmd_gen_audio_voice_name(self.context.as_ptr(), idx) };
        // SAFETY: the string is owned by the model; it is copied before returning.
        (!ptr.is_null()).then(|| {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        })
    }

    /// Returns a predefined voice as a bitmap that can be used as a speaker reference.
    ///
    /// The name is matched case-insensitively.
    ///
    /// **Experimental:** it follows upstream's audio-generation API.
    ///
    /// # Errors
    ///
    /// - [`MtmdGenAudioError::NotFound`] if there is no voice with that name.
    /// - [`MtmdGenAudioError::NulError`] if `name` contains a NUL byte.
    pub fn gen_audio_voice(&self, name: &str) -> Result<MtmdBitmap, MtmdGenAudioError> {
        let name = CString::new(name)?;
        let bitmap = unsafe {
            llama_cpp_sys_2::mtmd_gen_audio_get_voice(self.context.as_ptr(), name.as_ptr())
        };
        let bitmap = Ptr::new(bitmap).ok_or(MtmdGenAudioError::NotFound)?;
        Ok(MtmdBitmap { bitmap })
    }

    /// The pronunciation of `word` from the projector's letter-to-sound model, as phonemes
    /// separated by spaces.
    ///
    /// Returns `Ok(None)` when there is no pronunciation. Upstream reports "no letter-to-sound
    /// model" and "no pronunciation for this word" in the same way, so the two cannot be told
    /// apart. The result is never truncated, up to 1 MiB.
    ///
    /// **Experimental:** it follows upstream's audio-generation API.
    ///
    /// # Errors
    ///
    /// - [`MtmdGenAudioError::NulError`] if `word` contains a NUL byte.
    /// - [`MtmdGenAudioError::BufferTooLarge`] if the pronunciation is longer than 1 MiB.
    pub fn gen_audio_g2p(&self, word: &str) -> Result<Option<String>, MtmdGenAudioError> {
        let word = CString::new(word)?;
        call_with_growing_buffer(|buf| unsafe {
            llama_cpp_sys_2::mtmd_gen_audio_g2p(
                self.context.as_ptr(),
                word.as_ptr(),
                buf.as_mut_ptr().cast::<std::ffi::c_char>(),
                buf.len(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::params::LlamaModelParams;
    use crate::model::LlamaModel;
    use crate::test_env;

    static_assertions::assert_impl_all!(MtmdResampler: Send);
    static_assertions::assert_not_impl_any!(MtmdResampler: Sync);

    /// "NUL in transcript"
    #[test]
    fn nul_in_transcript() {
        let mut bitmap = MtmdBitmap::from_audio_data(&[0.0; 160]).unwrap();
        bitmap.set_transcript("first").unwrap();
        assert!(bitmap.set_transcript("bad\0text").is_err());
        bitmap.set_transcript("second").unwrap();
    }

    /// "Invalid rate"
    #[test]
    fn invalid_rate() {
        assert_eq!(
            MtmdResampler::new(0, 16_000).unwrap_err(),
            MtmdResampleError::InvalidRate {
                rate_in: 0,
                rate_out: 16_000
            }
        );
        assert!(MtmdResampler::new(16_000, 0).is_err());
        assert!(MtmdResampler::new(-1, 16_000).is_err());
    }

    /// "Passthrough"
    #[test]
    fn resampler_passthrough() {
        let mut resampler = MtmdResampler::new(16_000, 16_000).unwrap();
        let input: Vec<f32> = (0..1000_u16).map(|i| f32::from(i) / 1000.0).collect();
        let output = resampler.process(&input).unwrap();
        assert_eq!(output, input.as_slice());
    }

    /// "Downsampling stream"
    #[test]
    fn resampler_downsampling_stream() {
        let mut resampler = MtmdResampler::new(48_000, 16_000).unwrap();
        let input: Vec<f32> = (0..48_000_u32)
            .map(|i| (i as f32 * 0.05).sin() * 0.5)
            .collect();
        let mut total = 0;
        for chunk in input.chunks(4_800) {
            total += resampler.process(chunk).unwrap().len();
        }
        assert!(
            total.abs_diff(16_000) <= 64,
            "got {total} output samples, expected about 16000"
        );
    }

    /// "Empty input", in passthrough and in resampling mode
    #[test]
    fn resampler_empty_input() {
        for (rate_in, rate_out) in [(16_000, 16_000), (48_000, 16_000)] {
            let mut resampler = MtmdResampler::new(rate_in, rate_out).unwrap();
            assert!(resampler.process(&[]).unwrap().is_empty());
        }
    }

    /// A mono 16-bit PCM WAV file with `seconds` of silence.
    fn wav(sample_rate: u32, seconds: u32) -> Vec<u8> {
        let data_len = sample_rate * seconds * 2;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1_u16.to_le_bytes()); // mono
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
        out.extend_from_slice(&2_u16.to_le_bytes()); // block align
        out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.resize(out.len() + data_len as usize, 0);
        out
    }

    /// "WAV buffer"
    #[test]
    fn media_meta_wav_buffer() {
        let meta = mtmd_media_meta(&wav(16_000, 2)).expect("wav is recognized");
        assert_eq!(meta.media_type, MtmdMediaType::Audio);
        assert_eq!(meta.sample_rate, 16_000);
        let duration = meta.duration.expect("duration is known for wav");
        assert!((duration - 2.0).abs() < 0.05, "duration {duration}");
    }

    /// "Unrecognised bytes"
    #[test]
    fn media_meta_unrecognised_bytes() {
        assert_eq!(
            mtmd_media_meta(&[0xAB; 64]),
            Err(MtmdMediaMetaError::UnrecognizedFormat)
        );
    }

    #[test]
    fn gen_audio_type_conversions() {
        use llama_cpp_sys_2 as sys;
        let known = [
            (sys::MTMD_GEN_AUDIO_TYPE_NONE, MtmdGenAudioType::None),
            (
                sys::MTMD_GEN_AUDIO_TYPE_QWEN3TTS,
                MtmdGenAudioType::Qwen3Tts,
            ),
            (
                sys::MTMD_GEN_AUDIO_TYPE_POCKETTTS,
                MtmdGenAudioType::PocketTts,
            ),
            (sys::MTMD_GEN_AUDIO_TYPE_SOPRANO, MtmdGenAudioType::Soprano),
            (sys::MTMD_GEN_AUDIO_TYPE_LFM3A, MtmdGenAudioType::Lfm3a),
            (
                sys::MTMD_GEN_AUDIO_TYPE_CHATTERBOX,
                MtmdGenAudioType::Chatterbox,
            ),
            (sys::MTMD_GEN_AUDIO_TYPE_DRAMA3, MtmdGenAudioType::Drama3),
            (sys::MTMD_GEN_AUDIO_TYPE_ZONOS3, MtmdGenAudioType::Zonos3),
            (sys::MTMD_GEN_AUDIO_TYPE_YUE2, MtmdGenAudioType::Yue2),
            (
                sys::MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3,
                MtmdGenAudioType::MinimaxMusic3,
            ),
            (sys::MTMD_GEN_AUDIO_TYPE_FISH_S2, MtmdGenAudioType::FishS2),
            (sys::MTMD_GEN_AUDIO_TYPE_MOSHI, MtmdGenAudioType::Moshi),
            (sys::MTMD_GEN_AUDIO_TYPE_KOKORO, MtmdGenAudioType::Kokoro),
            (
                sys::MTMD_GEN_AUDIO_TYPE_TINY_VOCA,
                MtmdGenAudioType::TinyVoca,
            ),
            (sys::MTMD_GEN_AUDIO_TYPE_VOXCPM2, MtmdGenAudioType::Voxcpm2),
            (sys::MTMD_GEN_AUDIO_TYPE_REVERB, MtmdGenAudioType::Reverb),
        ];
        for (raw, expected) in known {
            assert_eq!(MtmdGenAudioType::from(raw), expected);
        }
        assert_eq!(
            MtmdGenAudioType::from(999 as sys::mtmd_gen_audio_type),
            MtmdGenAudioType::Unknown(999)
        );
        assert_eq!(
            MtmdMediaType::from(sys::MTMD_HELPER_MEDIA_TYPE_VIDEO),
            MtmdMediaType::Video
        );
        assert_eq!(
            MtmdMediaType::from(77 as sys::mtmd_helper_media_type),
            MtmdMediaType::Unknown
        );
    }

    /// "Long pronunciation": the call fails until the buffer exceeds 4 KiB.
    #[test]
    fn g2p_growth_loop_long_pronunciation() {
        let expected = "ab ".repeat(1024); // 3 KiB
        let mut calls = 0;
        let result = call_with_growing_buffer(|buf| {
            calls += 1;
            if buf.len() <= 4096 {
                return -1;
            }
            buf[..expected.len()].copy_from_slice(expected.as_bytes());
            i32::try_from(expected.len()).unwrap()
        });
        assert_eq!(result, Ok(Some(expected)));
        // 256, 512, 1024, 2048, 4096 fail, 8192 succeeds
        assert_eq!(calls, 6);
    }

    #[test]
    fn g2p_growth_loop_zero_is_none() {
        assert_eq!(call_with_growing_buffer(|_| 0), Ok(None));
    }

    #[test]
    fn g2p_growth_loop_gives_up_at_the_cap() {
        let mut largest = 0;
        let result = call_with_growing_buffer(|buf| {
            largest = largest.max(buf.len());
            -1
        });
        assert_eq!(result, Err(MtmdGenAudioError::BufferTooLarge));
        assert_eq!(largest, 1 << 20);
    }

    #[test]
    fn g2p_growth_loop_reports_other_errors() {
        assert_eq!(
            call_with_growing_buffer(|_| -5),
            Err(MtmdGenAudioError::Failed(-5))
        );
    }

    fn vision_context() -> (LlamaModel, MtmdContext) {
        let model = LlamaModel::load_from_file(
            test_env::backend(),
            test_env::vision_model_path(),
            &LlamaModelParams::default(),
        )
        .expect("load vision model");
        let mmproj = test_env::mmproj_path();
        let ctx = MtmdContext::init_from_file(
            mmproj.to_str().expect("utf8 path"),
            &model,
            &MtmdContextParams::default(),
        )
        .expect("init mtmd");
        (model, ctx)
    }

    /// "Options with the default value" equal upstream's defaults for the exposed fields.
    #[test]
    fn default_options_match_upstream() {
        let upstream = unsafe { llama_cpp_sys_2::mtmd_helper_init_opt_default() };
        let ours = MtmdHelperOptions::default().to_raw();
        assert_eq!(ours.audio_resample_sinc, upstream.audio_resample_sinc);
        assert_eq!(ours, upstream);

        let sinc = MtmdHelperOptions::default()
            .with_audio_resample_sinc(true)
            .to_raw();
        assert!(sinc.audio_resample_sinc);
        // Video parameters are untouched.
        assert_eq!(sinc.video_params, upstream.video_params);
    }

    /// "Options with a NUL path": rejected before anything is decoded.
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn options_with_nul_path() {
        let (_model, ctx) = vision_context();
        let err = MtmdBitmap::from_file_with_options(
            &ctx,
            "bad\0path.png",
            false,
            MtmdHelperOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err, MtmdBitmapError::CStringError(_)));
    }

    /// A 4x3 P6 PNM image, which Wuffs decodes.
    fn pnm_4x3() -> Vec<u8> {
        let mut buf = b"P6\n4 3\n255\n".to_vec();
        buf.extend((0..4 * 3 * 3).map(|i| (i * 7) as u8));
        buf
    }

    /// "PNM buffer accepted"
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn pnm_buffer_accepted() {
        let (_model, ctx) = vision_context();
        let bitmap = MtmdBitmap::from_buffer(&ctx, &pnm_4x3(), false).expect("pnm decodes");
        assert_eq!((bitmap.nx(), bitmap.ny()), (4, 3));
        assert!(!bitmap.is_audio());
    }

    /// "Default options match the plain constructors" (WAV buffer); skipped without audio.
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn default_options_match_plain_constructors() {
        let (_model, ctx) = vision_context();
        if !ctx.support_audio() {
            eprintln!("skipped: the projector has no audio input");
            return;
        }
        let wav = wav(16_000, 1);
        let plain = MtmdBitmap::from_buffer(&ctx, &wav, false).expect("plain");
        let with =
            MtmdBitmap::from_buffer_with_options(&ctx, &wav, false, MtmdHelperOptions::default())
                .expect("with options");
        assert_eq!(plain.data(), with.data());
    }

    /// "Sinc resampling selected": a 48 kHz WAV is resampled to the projector's rate.
    #[test]
    #[ignore = "needs LLAMA_TEST_AUDIO_MODEL and LLAMA_TEST_AUDIO_MMPROJ"]
    fn sinc_resampling_selected() {
        let model = test_env::load_model(&test_env::require_path(test_env::AUDIO_MODEL));
        let mmproj = test_env::require_path(test_env::AUDIO_MMPROJ);
        let ctx = MtmdContext::init_from_file(
            mmproj.to_str().expect("utf8 path"),
            &model,
            &MtmdContextParams::default(),
        )
        .expect("init mtmd");
        assert!(ctx.support_audio(), "the projector must accept audio");

        let wav = wav(48_000, 1);
        let default = MtmdBitmap::from_buffer(&ctx, &wav, false).expect("default");
        let sinc = MtmdBitmap::from_buffer_with_options(
            &ctx,
            &wav,
            false,
            MtmdHelperOptions::default().with_audio_resample_sinc(true),
        )
        .expect("sinc");
        assert!(default.is_audio() && sinc.is_audio());
        assert!(!sinc.data().is_empty());
    }

    /// "Set transcript" followed by tokenization
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn set_transcript_then_tokenize() {
        let (_model, ctx) = vision_context();
        let mut bitmap = MtmdBitmap::from_image_data(64, 64, &[128; 64 * 64 * 3]).unwrap();
        bitmap.set_transcript("hello world").unwrap();
        let text = MtmdInputText {
            text: format!("Look: {}", mtmd_default_marker()),
            add_special: true,
            parse_special: true,
        };
        let chunks = ctx.tokenize(text, &[&bitmap]).expect("tokenize");
        assert!(!chunks.is_empty());
    }

    /// "Vision-only projector"
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn gen_audio_vision_only_projector() {
        let (_model, ctx) = vision_context();
        let info = ctx.gen_audio_info();
        assert_eq!(info.audio_type, MtmdGenAudioType::None);
        assert_eq!(info.n_voices, 0);
        assert_eq!(info.model_variant, None);
    }

    /// "Index out of range"
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn gen_audio_voice_name_out_of_range() {
        let (_model, ctx) = vision_context();
        let n_voices = ctx.gen_audio_info().n_voices;
        assert_eq!(ctx.gen_audio_voice_name(n_voices), None);
    }

    /// "Unknown voice name"
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn gen_audio_unknown_voice_name() {
        let (_model, ctx) = vision_context();
        assert!(matches!(
            ctx.gen_audio_voice("does-not-exist"),
            Err(MtmdGenAudioError::NotFound)
        ));
    }

    /// "No letter-to-sound model"
    #[test]
    #[ignore = "needs LLAMA_TEST_VISION_MODEL and LLAMA_TEST_MMPROJ"]
    fn gen_audio_g2p_without_model() {
        let (_model, ctx) = vision_context();
        assert_eq!(ctx.gen_audio_g2p("hello"), Ok(None));
    }
}
