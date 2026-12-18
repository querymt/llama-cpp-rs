//! Test-only helpers that resolve model paths from the environment.
//!
//! Tests that need a real model are `#[ignore]` and read the model path from one of the
//! variables below. They panic with a message naming the variable when it is unset.
//!
//! | Variable | Model |
//! |---|---|
//! | `LLAMA_TEST_MODEL` | a small generative chat GGUF |
//! | `LLAMA_TEST_EMBED_MODEL` | an encoder embedding GGUF (BERT-style) |
//! | `LLAMA_TEST_MTP_MODEL` | a GGUF with an MTP head |
//! | `LLAMA_TEST_MOE_MODEL` | optional: a mixture-of-experts GGUF |
//! | `LLAMA_TEST_VISION_MODEL` + `LLAMA_TEST_MMPROJ` | a vision model and its vision-only mmproj |
//! | `LLAMA_TEST_AUDIO_MODEL` + `LLAMA_TEST_AUDIO_MMPROJ` | optional: a model and an mmproj that can take audio input |

use std::path::PathBuf;
use std::sync::OnceLock;

use crate::llama_backend::LlamaBackend;
use crate::model::params::LlamaModelParams;
use crate::model::LlamaModel;

/// The process-wide backend shared by all model-backed tests.
///
/// `LlamaBackend::init` can only succeed once per process, and tests run in parallel
/// threads, so they all go through this accessor. The backend is never dropped.
pub(crate) fn backend() -> &'static LlamaBackend {
    static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
    BACKEND.get_or_init(|| LlamaBackend::init().expect("backend init"))
}

/// Load the model at `path` with default parameters on the shared backend.
pub(crate) fn load_model(path: &std::path::Path) -> LlamaModel {
    LlamaModel::load_from_file(backend(), path, &LlamaModelParams::default())
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()))
}

/// A small generative chat GGUF.
pub(crate) const MODEL: &str = "LLAMA_TEST_MODEL";
/// An encoder embedding GGUF.
pub(crate) const EMBED_MODEL: &str = "LLAMA_TEST_EMBED_MODEL";
/// A GGUF with an MTP head.
pub(crate) const MTP_MODEL: &str = "LLAMA_TEST_MTP_MODEL";
/// An optional mixture-of-experts GGUF.
#[allow(dead_code)]
pub(crate) const MOE_MODEL: &str = "LLAMA_TEST_MOE_MODEL";
/// Part 1 of a two-part split GGUF.
pub(crate) const SPLIT_MODEL: &str = "LLAMA_TEST_SPLIT_MODEL";
/// Part 2 of the split GGUF in [`SPLIT_MODEL`].
pub(crate) const SPLIT_MODEL_PART2: &str = "LLAMA_TEST_SPLIT_MODEL_PART2";
/// A vision model.
#[allow(dead_code)]
pub(crate) const VISION_MODEL: &str = "LLAMA_TEST_VISION_MODEL";
/// The vision-only multimodal projector for [`VISION_MODEL`].
#[allow(dead_code)]
pub(crate) const MMPROJ: &str = "LLAMA_TEST_MMPROJ";

/// An optional model whose projector accepts audio input.
#[allow(dead_code)]
pub(crate) const AUDIO_MODEL: &str = "LLAMA_TEST_AUDIO_MODEL";
/// The audio-capable multimodal projector for [`AUDIO_MODEL`].
#[allow(dead_code)]
pub(crate) const AUDIO_MMPROJ: &str = "LLAMA_TEST_AUDIO_MMPROJ";

/// Resolve the path in environment variable `var`, panicking with a message that names
/// the variable when it is unset or empty.
pub(crate) fn require_path(var: &str) -> PathBuf {
    match std::env::var_os(var) {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => panic!("environment variable {var} must point to a model file for this test"),
    }
}

/// Path of the generative test model (`LLAMA_TEST_MODEL`).
pub(crate) fn model_path() -> PathBuf {
    require_path(MODEL)
}

/// Path of the embedding test model (`LLAMA_TEST_EMBED_MODEL`).
pub(crate) fn embed_model_path() -> PathBuf {
    require_path(EMBED_MODEL)
}

/// Path of the MTP test model (`LLAMA_TEST_MTP_MODEL`).
pub(crate) fn mtp_model_path() -> PathBuf {
    require_path(MTP_MODEL)
}

/// Path of the mixture-of-experts test model (`LLAMA_TEST_MOE_MODEL`).
#[allow(dead_code)]
pub(crate) fn moe_model_path() -> PathBuf {
    require_path(MOE_MODEL)
}

/// Path of the vision test model (`LLAMA_TEST_VISION_MODEL`).
#[allow(dead_code)]
pub(crate) fn vision_model_path() -> PathBuf {
    require_path(VISION_MODEL)
}

/// Path of the vision-only projector (`LLAMA_TEST_MMPROJ`).
#[allow(dead_code)]
pub(crate) fn mmproj_path() -> PathBuf {
    require_path(MMPROJ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "LLAMA_TEST_DOES_NOT_EXIST_XYZ")]
    fn unset_variable_is_named_in_panic() {
        require_path("LLAMA_TEST_DOES_NOT_EXIST_XYZ");
    }
}
