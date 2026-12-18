//! utilities for working with session files

use crate::context::LlamaContext;
use crate::token::LlamaToken;
use std::ffi::{CString, NulError};
use std::fmt::{Debug, Formatter};
use std::path::{Path, PathBuf};

/// Flags for state sequence operations.
///
/// These flags control what parts of the state are included when saving/restoring
/// sequence state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaStateSeqFlags(pub(crate) llama_cpp_sys_2::llama_state_seq_flags);

impl LlamaStateSeqFlags {
    /// Work only with partial states, such as SWA KV cache or recurrent cache (e.g. Mamba).
    ///
    /// This flag is useful when you only want to save/restore the recurrent state
    /// without affecting the KV cache.
    pub const PARTIAL_ONLY: LlamaStateSeqFlags = LlamaStateSeqFlags(1);

    /// Keep the copied data on device (GPU) memory rather than host.
    ///
    /// Getting the state for a `seq_id` with this flag invalidates all
    /// prior states obtained for that `seq_id` with this flag set.
    pub const ON_DEVICE: LlamaStateSeqFlags = LlamaStateSeqFlags(2);

    /// Create an empty flags set.
    pub const fn empty() -> LlamaStateSeqFlags {
        LlamaStateSeqFlags(0)
    }

    /// Get the raw flags value.
    pub const fn bits(&self) -> u32 {
        self.0
    }

    /// Construct from raw bits.
    pub const fn from_bits(bits: u32) -> LlamaStateSeqFlags {
        LlamaStateSeqFlags(bits)
    }

    /// Check if a flag is set.
    pub const fn contains(&self, other: LlamaStateSeqFlags) -> bool {
        (self.0 & other.0) != 0
    }
}

impl Default for LlamaStateSeqFlags {
    fn default() -> Self {
        Self::empty()
    }
}

impl std::ops::BitOr for LlamaStateSeqFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Failed to save a sequence state file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum SaveSeqStateError {
    /// llama.cpp failed to save the sequence state file
    #[error("Failed to save sequence state file")]
    FailedToSave,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),
}

/// Failed to load a sequence state file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LoadSeqStateError {
    /// llama.cpp failed to load the sequence state file
    #[error("Failed to load sequence state file")]
    FailedToLoad,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),

    /// Insufficient max length
    #[error("max_length is not large enough to hold {n_out} (was {max_tokens})")]
    InsufficientMaxLength {
        /// The length of the loaded sequence
        n_out: usize,
        /// The maximum length
        max_tokens: usize,
    },
}

/// Failed to save a Session file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum SaveSessionError {
    /// llama.cpp failed to save the session file
    #[error("Failed to save session file")]
    FailedToSave,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),
}

/// Failed to load a Session file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LoadSessionError {
    /// llama.cpp failed to load the session file
    #[error("Failed to load session file")]
    FailedToLoad,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),

    /// Insufficient max length
    #[error("max_length is not large enough to hold {n_out} (was {max_tokens})")]
    InsufficientMaxLength {
        /// The length of the session file
        n_out: usize,
        /// The maximum length
        max_tokens: usize,
    },
}

impl LlamaContext<'_> {
    /// Save the current session to a file.
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to save to.
    /// * `tokens` - The tokens to associate the session with. This should be a prefix of a sequence of tokens that the context has processed, so that the relevant KV caches are already filled.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to save the session file.
    #[deprecated(since = "0.1.136", note = "Use `state_save_file` instead")]
    pub fn save_session_file(
        &self,
        path_session: impl AsRef<Path>,
        tokens: &[LlamaToken],
    ) -> Result<(), SaveSessionError> {
        self.state_save_file(path_session, tokens)
    }
    /// Load a session file into the current context.
    ///
    /// You still need to pass the returned tokens to the context for inference to work. What this function buys you is that the KV caches are already filled with the relevant data.
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to load from. It must be a session file from a compatible context, otherwise the function will error.
    /// * `max_tokens` - The maximum token length of the loaded session. If the session was saved with a longer length, the function will error.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to load the session file. (e.g. the file does not exist, is not a session file, etc.)
    #[deprecated(since = "0.1.136", note = "Use `state_load_file` instead")]
    pub fn load_session_file(
        &mut self,
        path_session: impl AsRef<Path>,
        max_tokens: usize,
    ) -> Result<Vec<LlamaToken>, LoadSessionError> {
        self.state_load_file(path_session, max_tokens)
    }

    /// Save the full state to a file.
    ///
    /// This is the non-deprecated replacement for [`save_session_file`](Self::save_session_file).
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to save to.
    /// * `tokens` - The tokens to associate the state with. This should be a prefix of a sequence
    ///   of tokens that the context has processed, so that the relevant KV caches are already filled.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to save
    /// the state file.
    pub fn state_save_file(
        &self,
        path_session: impl AsRef<Path>,
        tokens: &[LlamaToken],
    ) -> Result<(), SaveSessionError> {
        let path = path_session.as_ref();
        let path = path
            .to_str()
            .ok_or_else(|| SaveSessionError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;

        if unsafe {
            llama_cpp_sys_2::llama_state_save_file(
                self.synchronizable_ptr(),
                cstr.as_ptr(),
                tokens.as_ptr().cast::<llama_cpp_sys_2::llama_token>(),
                tokens.len(),
            )
        } {
            Ok(())
        } else {
            Err(SaveSessionError::FailedToSave)
        }
    }

    /// Load a state file into the current context.
    ///
    /// This is the non-deprecated replacement for [`load_session_file`](Self::load_session_file).
    ///
    /// You still need to pass the returned tokens to the context for inference to work. What this
    /// function buys you is that the KV caches are already filled with the relevant data.
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to load from. It must be a state file from a compatible context,
    ///   otherwise the function will error.
    /// * `max_tokens` - The maximum token length of the loaded state. If the state was saved with a
    ///   longer length, the function will error.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to load
    /// the state file.
    pub fn state_load_file(
        &mut self,
        path_session: impl AsRef<Path>,
        max_tokens: usize,
    ) -> Result<Vec<LlamaToken>, LoadSessionError> {
        let path = path_session.as_ref();
        let path = path
            .to_str()
            .ok_or(LoadSessionError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let mut tokens: Vec<LlamaToken> = Vec::with_capacity(max_tokens);
        let mut n_out = 0;

        // SAFETY: cast is valid as LlamaToken is repr(transparent)
        let tokens_out = tokens.as_mut_ptr().cast::<llama_cpp_sys_2::llama_token>();

        let success = unsafe {
            llama_cpp_sys_2::llama_state_load_file(
                self.context.as_mut_ptr(),
                cstr.as_ptr(),
                tokens_out,
                max_tokens,
                &mut n_out,
            )
        };
        if success {
            if n_out > max_tokens {
                return Err(LoadSessionError::InsufficientMaxLength { n_out, max_tokens });
            }
            // SAFETY: we checked that n_out <= max_tokens and llama.cpp promises that n_out tokens will be written
            unsafe {
                tokens.set_len(n_out);
            }
            Ok(tokens)
        } else {
            Err(LoadSessionError::FailedToLoad)
        }
    }

    /// Save state for a single sequence to a file.
    ///
    /// This enables saving state for individual sequences, which is useful for multi-sequence
    /// inference scenarios.
    ///
    /// # Parameters
    ///
    /// * `filepath` - The file to save to.
    /// * `seq_id` - The sequence ID whose state to save.
    /// * `tokens` - The tokens to associate with the saved state.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to save
    /// the sequence state file.
    ///
    /// # Returns
    ///
    /// The number of bytes written on success.
    pub fn state_seq_save_file(
        &self,
        filepath: impl AsRef<Path>,
        seq_id: i32,
        tokens: &[LlamaToken],
    ) -> Result<usize, SaveSeqStateError> {
        let path = filepath.as_ref();
        let path = path
            .to_str()
            .ok_or_else(|| SaveSeqStateError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;

        let bytes_written = unsafe {
            llama_cpp_sys_2::llama_state_seq_save_file(
                self.synchronizable_ptr(),
                cstr.as_ptr(),
                seq_id,
                tokens.as_ptr().cast::<llama_cpp_sys_2::llama_token>(),
                tokens.len(),
            )
        };

        if bytes_written == 0 {
            Err(SaveSeqStateError::FailedToSave)
        } else {
            Ok(bytes_written)
        }
    }

    /// Load state for a single sequence from a file.
    ///
    /// This enables loading state for individual sequences, which is useful for multi-sequence
    /// inference scenarios.
    ///
    /// # Parameters
    ///
    /// * `filepath` - The file to load from.
    /// * `dest_seq_id` - The destination sequence ID to load the state into.
    /// * `max_tokens` - The maximum number of tokens to read.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to load
    /// the sequence state file.
    ///
    /// # Returns
    ///
    /// A tuple of `(tokens, bytes_read)` on success.
    pub fn state_seq_load_file(
        &mut self,
        filepath: impl AsRef<Path>,
        dest_seq_id: i32,
        max_tokens: usize,
    ) -> Result<(Vec<LlamaToken>, usize), LoadSeqStateError> {
        let path = filepath.as_ref();
        let path = path
            .to_str()
            .ok_or(LoadSeqStateError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let mut tokens: Vec<LlamaToken> = Vec::with_capacity(max_tokens);
        let mut n_out = 0;

        // SAFETY: cast is valid as LlamaToken is repr(transparent)
        let tokens_out = tokens.as_mut_ptr().cast::<llama_cpp_sys_2::llama_token>();

        let bytes_read = unsafe {
            llama_cpp_sys_2::llama_state_seq_load_file(
                self.context.as_mut_ptr(),
                cstr.as_ptr(),
                dest_seq_id,
                tokens_out,
                max_tokens,
                &mut n_out,
            )
        };

        if bytes_read == 0 {
            return Err(LoadSeqStateError::FailedToLoad);
        }

        if n_out > max_tokens {
            return Err(LoadSeqStateError::InsufficientMaxLength { n_out, max_tokens });
        }

        // SAFETY: we checked that n_out <= max_tokens and llama.cpp promises that n_out tokens will be written
        unsafe {
            tokens.set_len(n_out);
        }

        Ok((tokens, bytes_read))
    }

    /// Returns the maximum size in bytes of the state (rng, logits, embedding
    /// and `kv_cache`) - will often be smaller after compacting tokens
    #[must_use]
    pub fn get_state_size(&self) -> usize {
        unsafe { llama_cpp_sys_2::llama_state_get_size(self.synchronizable_ptr()) }
    }

    /// Copies the state to the specified destination address.
    ///
    /// Returns the number of bytes copied
    ///
    /// # Safety
    ///
    /// `dest` must point to a writable buffer of at least [`get_state_size`](Self::get_state_size)
    /// bytes.
    pub unsafe fn copy_state_data(&self, dest: *mut u8) -> usize {
        // The caller guarantees the buffer size, so the bound is not re-queried (which
        // would serialize the whole state a second time).
        unsafe {
            llama_cpp_sys_2::llama_state_get_data(self.synchronizable_ptr(), dest, usize::MAX)
        }
    }

    /// Set the state reading from the specified buffer.
    ///
    /// Returns the number of bytes read, or 0 on failure (for example when `src` is truncated).
    ///
    /// # Safety
    ///
    /// `src` must contain state previously produced by [`copy_state_data`](Self::copy_state_data)
    /// for a compatible context.
    pub unsafe fn set_state_data(&mut self, src: &[u8]) -> usize {
        unsafe {
            llama_cpp_sys_2::llama_state_set_data(
                self.context.as_mut_ptr(),
                src.as_ptr(),
                src.len(),
            )
        }
    }

    /// Get the size of the state for a single sequence with optional flags.
    ///
    /// This is the extended version that supports flags for partial state operations.
    ///
    /// # Parameters
    ///
    /// * `seq_id` - The sequence ID to get the state size for.
    /// * `flags` - Optional flags (e.g., [`LlamaStateSeqFlags::PARTIAL_ONLY`]).
    ///
    /// # Returns
    ///
    /// The size in bytes needed to store the sequence state.
    #[must_use]
    pub fn state_seq_get_size_ext(&self, seq_id: i32, flags: LlamaStateSeqFlags) -> usize {
        unsafe {
            llama_cpp_sys_2::llama_state_seq_get_size_ext(
                self.synchronizable_ptr(),
                seq_id,
                flags.0,
            )
        }
    }

    /// Copy the state of a single sequence into the specified buffer with optional flags.
    ///
    /// This is the extended version that supports flags for partial state operations.
    ///
    /// # Parameters
    ///
    /// * `dest` - Destination buffer to copy state into.
    /// * `seq_id` - The sequence ID to get the state for.
    /// * `flags` - Optional flags (e.g., [`LlamaStateSeqFlags::PARTIAL_ONLY`]).
    ///
    /// # Safety
    ///
    /// Destination needs to have allocated enough memory.
    ///
    /// # Returns
    ///
    /// The number of bytes copied.
    pub unsafe fn state_seq_get_data_ext(
        &self,
        dest: *mut u8,
        seq_id: i32,
        flags: LlamaStateSeqFlags,
    ) -> usize {
        unsafe {
            llama_cpp_sys_2::llama_state_seq_get_data_ext(
                self.synchronizable_ptr(),
                dest,
                usize::MAX,
                seq_id,
                flags.0,
            )
        }
    }

    /// Set the state for a single sequence from the specified buffer with optional flags.
    ///
    /// This is the extended version that supports flags for partial state operations.
    /// Useful for restoring only the recurrent/partial state without affecting the KV cache.
    ///
    /// # Parameters
    ///
    /// * `src` - Source buffer containing the state data.
    /// * `dest_seq_id` - The destination sequence ID to load the state into.
    /// * `flags` - Optional flags (e.g., [`LlamaStateSeqFlags::PARTIAL_ONLY`]).
    ///
    /// # Safety
    ///
    /// The source buffer must contain valid state data.
    ///
    /// # Returns
    ///
    /// Positive on success, zero on failure.
    pub unsafe fn state_seq_set_data_ext(
        &mut self,
        src: &[u8],
        dest_seq_id: i32,
        flags: LlamaStateSeqFlags,
    ) -> bool {
        unsafe {
            llama_cpp_sys_2::llama_state_seq_set_data_ext(
                self.context.as_mut_ptr(),
                src.as_ptr(),
                src.len(),
                dest_seq_id,
                flags.0,
            ) > 0
        }
    }

    /// Serialize sequence `seq_id`'s state into an opaque [`SeqState`].
    ///
    /// Enables save/restore of context state at arbitrary points in a
    /// sequence. This is particularly useful on architectures where
    /// `clear_kv_cache_seq` cannot roll back partial state (Mamba, RWKV,
    /// Gated Delta Networks, and other recurrent / hybrid-recurrent
    /// models): pair with [`LlamaStateSeqFlags::PARTIAL_ONLY`] to save
    /// just the running recurrent and SWA state, then restore it via
    /// [`Self::state_seq_set`] to effectively "rewind" the sequence.
    ///
    /// The returned [`SeqState`] is opaque — its bytes cannot be
    /// inspected or forged from safe code, so [`Self::state_seq_set`]
    /// only ever sees data produced by this method.
    ///
    /// Wraps `llama_state_seq_get_data_ext`.
    ///
    /// # Errors
    ///
    /// Returns [`StateSeqError::SizeMismatch`] if llama.cpp writes a
    /// different number of bytes than the reported state size.
    pub fn state_seq_get(
        &self,
        seq_id: i32,
        flags: LlamaStateSeqFlags,
    ) -> Result<SeqState, crate::StateSeqError> {
        let size = unsafe {
            llama_cpp_sys_2::llama_state_seq_get_size_ext(
                self.synchronizable_ptr(),
                seq_id,
                flags.0,
            )
        };
        let mut bytes = vec![0u8; size];
        let n = unsafe {
            llama_cpp_sys_2::llama_state_seq_get_data_ext(
                self.synchronizable_ptr(),
                bytes.as_mut_ptr(),
                size,
                seq_id,
                flags.0,
            )
        };
        if n != size {
            return Err(crate::StateSeqError::SizeMismatch {
                expected: size,
                actual: n,
            });
        }
        Ok(SeqState { bytes, flags })
    }

    /// Restore sequence state previously captured by [`Self::state_seq_get`]
    /// into `seq_id`.
    ///
    /// Cross-sequence restore (`seq_id` different from the sequence the
    /// state was captured from) is supported — llama.cpp treats the
    /// destination sequence id independently of the source.
    ///
    /// Wraps `llama_state_seq_set_data_ext`.
    ///
    /// # Errors
    ///
    /// Returns [`StateSeqError::SizeMismatch`] if llama.cpp reads a
    /// different number of bytes than the state buffer contains — this
    /// covers shape mismatches (different `n_ctx`, `n_layer`, quantization,
    /// etc.) that llama.cpp's own deserializer detects and aborts on.
    pub fn state_seq_set(
        &mut self,
        state: &SeqState,
        seq_id: i32,
    ) -> Result<(), crate::StateSeqError> {
        let n = unsafe {
            llama_cpp_sys_2::llama_state_seq_set_data_ext(
                self.context.as_mut_ptr(),
                state.bytes.as_ptr(),
                state.bytes.len(),
                seq_id,
                state.flags.0,
            )
        };
        if n != state.bytes.len() {
            return Err(crate::StateSeqError::SizeMismatch {
                expected: state.bytes.len(),
                actual: n,
            });
        }
        Ok(())
    }
}

/// Opaque, immutable snapshot of a single sequence's state.
///
/// Produced by [`LlamaContext::state_seq_get`] and consumed by
/// [`LlamaContext::state_seq_set`]. Bytes cannot be constructed, forged,
/// or mutated from safe code — the only way to obtain a `SeqState` is
/// via a get call, which guarantees the payload came from llama.cpp
/// itself. Combined with llama.cpp's own shape validation on the
/// deserialize path, this closes the "arbitrary bytes into C parser"
/// unsoundness that motivates the unsafe raw setters.
///
/// The state carries the flag set it was captured with; restore uses
/// those same flags automatically so the byte layout always matches.
#[derive(Clone)]
pub struct SeqState {
    bytes: Vec<u8>,
    flags: LlamaStateSeqFlags,
}

impl SeqState {
    /// The flag set that was used to capture this state.
    #[must_use]
    pub fn flags(&self) -> LlamaStateSeqFlags {
        self.flags
    }

    /// Size in bytes of the serialized state.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

impl Debug for SeqState {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SeqState")
            .field("byte_len", &self.bytes.len())
            .field("flags", &self.flags)
            .finish()
    }
}

#[cfg(feature = "common")]
impl LlamaContext<'_> {
    /// The compatibility id of this context's sequence states.
    ///
    /// The id covers the sequence-state layout (the cache layers, the number of recurrent-state
    /// snapshots per sequence) and the position-encoding (`RoPE`) settings of the context. It does
    /// not depend on the tokens in the context. Compare the id of the context that saved a
    /// sequence state with the id of the context that is about to load it, before calling
    /// [`state_seq_set`](Self::state_seq_set) or
    /// [`state_seq_load_file`](Self::state_seq_load_file).
    ///
    /// Equal ids do not prove that the states match: the model weights and the adapters are not
    /// part of the id, so the caller must check those separately.
    ///
    /// llama.cpp reads this through its `src/llama-ext.h` staging header, which may change
    /// between releases.
    #[must_use]
    pub fn state_seq_compat_id(&self) -> u64 {
        unsafe { llama_cpp_sys_2::llama_rs_state_seq_compat_id(self.context.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use crate::context::params::LlamaContextParams;
    use crate::context::LlamaContext;
    use crate::llama_batch::LlamaBatch;
    use crate::model::LlamaModel;
    use crate::test_env;
    use crate::token::LlamaToken;

    const PROMPT: &str = "The quick brown fox jumps over the lazy dog.";

    fn context(model: &LlamaModel) -> LlamaContext<'_> {
        model
            .new_context(
                test_env::backend(),
                LlamaContextParams::default().with_n_ctx(std::num::NonZeroU32::new(256)),
            )
            .expect("context")
    }

    fn prompt_tokens(model: &LlamaModel) -> Vec<LlamaToken> {
        model.vocab().tokenize(PROMPT.as_bytes(), true, false)
    }

    /// Decode `tokens` at positions `start..` on sequence 0, with logits on the last token.
    fn decode_tokens(ctx: &mut LlamaContext<'_>, tokens: &[LlamaToken], start: i32) {
        let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
        for (i, token) in tokens.iter().enumerate() {
            let pos = start + i32::try_from(i).unwrap();
            batch
                .add(*token, pos, &[0], i + 1 == tokens.len())
                .expect("batch add");
        }
        ctx.decode(&mut batch).expect("decode");
    }

    fn argmax(logits: &[f32]) -> LlamaToken {
        let (idx, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        LlamaToken::new(i32::try_from(idx).unwrap())
    }

    /// Decode one more token on `ctx` at position `pos` and return the resulting logits.
    fn next_logits(ctx: &mut LlamaContext<'_>, token: LlamaToken, pos: i32) -> Vec<f32> {
        decode_tokens(ctx, &[token], pos);
        ctx.get_logits_ith(0).to_vec()
    }

    struct Setup {
        model: LlamaModel,
        tokens: Vec<LlamaToken>,
    }

    fn setup() -> Setup {
        let model = test_env::load_model(&test_env::model_path());
        let tokens = prompt_tokens(&model);
        Setup { model, tokens }
    }

    /// Decode the prompt on a fresh context; returns the context and the argmax next token.
    fn primed<'a>(s: &'a Setup) -> (LlamaContext<'a>, LlamaToken) {
        let mut ctx = context(&s.model);
        decode_tokens(&mut ctx, &s.tokens, 0);
        let next = argmax(ctx.get_logits_ith(i32::try_from(s.tokens.len() - 1).unwrap_or(0)));
        (ctx, next)
    }

    fn tmp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("llama-cpp-2-{}-{name}.bin", std::process::id()))
    }

    /// "Round-trip through session file"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    #[allow(deprecated)]
    fn round_trip_through_session_file() {
        let s = setup();
        let (mut a, next) = primed(&s);
        let path = tmp_path("roundtrip");
        a.save_session_file(&path, &s.tokens).expect("save");

        let mut b = context(&s.model);
        let loaded = b.load_session_file(&path, 256).expect("load");
        assert_eq!(loaded, s.tokens);

        let pos = i32::try_from(s.tokens.len()).unwrap();
        let la = next_logits(&mut a, next, pos);
        let lb = next_logits(&mut b, next, pos);
        assert_eq!(la, lb);
        let _ = std::fs::remove_file(&path);
    }

    /// "Interchangeable with state_*_file"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    #[allow(deprecated)]
    fn session_file_interchangeable_with_state_files() {
        let s = setup();
        let (a, _) = primed(&s);
        let path = tmp_path("interchange");
        a.save_session_file(&path, &s.tokens).expect("save");
        let mut b = context(&s.model);
        let loaded = b.state_load_file(&path, 256).expect("state_load_file");
        assert_eq!(loaded, s.tokens);

        // and the reverse direction
        a.state_save_file(&path, &s.tokens)
            .expect("state_save_file");
        let mut c = context(&s.model);
        let loaded = c.load_session_file(&path, 256).expect("load_session_file");
        assert_eq!(loaded, s.tokens);
        let _ = std::fs::remove_file(&path);
    }

    /// "Size bounds copied bytes"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn size_bounds_copied_bytes() {
        let s = setup();
        let (ctx, _) = primed(&s);
        let size = ctx.get_state_size();
        let mut buf = vec![0u8; size];
        let copied = unsafe { ctx.copy_state_data(buf.as_mut_ptr()) };
        assert!(copied > 0);
        assert!(copied <= size);
    }

    /// "In-memory round trip"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn in_memory_round_trip() {
        let s = setup();
        let (mut a, next) = primed(&s);
        let mut buf = vec![0u8; a.get_state_size()];
        let copied = unsafe { a.copy_state_data(buf.as_mut_ptr()) };
        buf.truncate(copied);

        let mut b = context(&s.model);
        let read = unsafe { b.set_state_data(&buf) };
        assert_eq!(read, copied);

        let pos = i32::try_from(s.tokens.len()).unwrap();
        assert_eq!(
            next_logits(&mut a, next, pos),
            next_logits(&mut b, next, pos)
        );
    }

    /// "Truncated buffer does not overread"
    #[test]
    #[ignore = "needs LLAMA_TEST_MODEL"]
    fn truncated_buffer_does_not_overread() {
        let s = setup();
        let (a, _) = primed(&s);
        let mut buf = vec![0u8; a.get_state_size()];
        let copied = unsafe { a.copy_state_data(buf.as_mut_ptr()) };
        assert!(copied > 1);

        // Place the truncated state at the very end of its own allocation so that an
        // over-read would run off the buffer (caught by the allocator / sanitizers).
        let truncated: Box<[u8]> = buf[..copied / 2].to_vec().into_boxed_slice();
        let mut b = context(&s.model);
        let read = unsafe { b.set_state_data(&truncated) };
        assert_eq!(read, 0);
    }

    /// "Same model and parameters"
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "live: needs LLAMA_TEST_MODEL"]
    fn compat_id_same_model_and_parameters() {
        let model = test_env::load_model(&test_env::model_path());
        let a = context(&model);
        let b = context(&model);
        assert_eq!(a.state_seq_compat_id(), b.state_seq_compat_id());
    }

    /// "Independent of tokens"
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "live: needs LLAMA_TEST_MODEL"]
    fn compat_id_independent_of_tokens() {
        let model = test_env::load_model(&test_env::model_path());
        let mut ctx = context(&model);
        let before = ctx.state_seq_compat_id();
        decode_tokens(&mut ctx, &prompt_tokens(&model), 0);
        assert_eq!(ctx.state_seq_compat_id(), before);
    }

    /// "Different layout"
    #[cfg(feature = "common")]
    #[test]
    #[ignore = "live: needs LLAMA_TEST_MODEL"]
    fn compat_id_different_layout() {
        let model = test_env::load_model(&test_env::model_path());
        let with = |n_rs_seq: u32| {
            model
                .new_context(
                    test_env::backend(),
                    LlamaContextParams::default()
                        .with_n_ctx(std::num::NonZeroU32::new(256))
                        .with_n_rs_seq(n_rs_seq),
                )
                .expect("context")
                .state_seq_compat_id()
        };
        assert_ne!(with(0), with(1));
    }
}
