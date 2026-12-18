#pragma once

#include "llama.cpp/include/llama.h"

#include <stdbool.h>
#include <stddef.h>

struct llama_model;
struct llama_sampler;
struct llama_rs_mtp_speculative;
struct llama_vocab;

#include "wrapper_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

llama_rs_status llama_rs_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar);

struct llama_sampler * llama_rs_sampler_init_grammar(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root);

struct llama_sampler * llama_rs_sampler_init_grammar_lazy(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens);

struct llama_sampler * llama_rs_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens);

llama_rs_status llama_rs_sampler_accept(struct llama_sampler * sampler, llama_token token);

// An extra model fitted together with the main one, as plain data. It maps to
// common_fit_extra_model: the paths, the params of the extra model's context (and model),
// whether it shares the main model's weights (true for an MTP context), and whether its context
// is created with the main context as ctx_other, so that the two share compute buffers.
struct llama_rs_fit_extra {
    const char * const * paths;
    size_t n_paths;
    bool shares_model;
    bool shares_compute;
    struct llama_model_params mparams;
    struct llama_context_params cparams;
};

// Fit model/context params to device memory (wraps llama.cpp's common_fit_params).
// `paths` lists every file of the model, in load order. `extra` is optional (may be NULL).
// `tensor_buft_overrides` is the writable output buffer; entries already set on `mparams` are
// the caller's responsibility to place at its front. Returns common_params_fit_status as an
// int: 0 = success, 1 = failure, 2 = error.
int llama_rs_fit_params(
    const char * const * paths,
    size_t n_paths,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    const struct llama_rs_fit_extra * extra,
    enum ggml_log_level log_level);

// Kinds of draft that llama_rs_moe_cache_fit measures next to the target model.
#define LLAMA_RS_MOE_CACHE_FIT_DRAFT_NONE  0
#define LLAMA_RS_MOE_CACHE_FIT_DRAFT_MTP   1 // an MTP context on the weights of the target
#define LLAMA_RS_MOE_CACHE_FIT_DRAFT_MODEL 2 // a separate draft model (draft_paths)

// Options of llama_rs_moe_cache_fit, as plain data.
struct llama_rs_moe_cache_fit_options {
    // Memory to leave free per device in bytes. n_margins == 0 keeps upstream's default (1 GiB
    // per device). A list shorter than the device count repeats its last entry.
    const size_t * margins;
    size_t n_margins;
    // Whether the layer fit (llama_rs_fit_params) follows: only matters for an unset context size
    // with more than one sequence.
    bool fit_after;
    // Measurement logs at debug level instead of errors only.
    bool verbose;
    // Values that are kept even when they hold their default (upstream's moe_cache_fit_keep).
    bool keep_load_mode;
    bool keep_threads;
    bool keep_threads_batch;
    bool keep_ubatch;
    bool keep_batch;
    // LLAMA_RS_MOE_CACHE_FIT_DRAFT_*. draft_paths / n_draft_paths are read for _MODEL only.
    int32_t draft_kind;
    const char * const * draft_paths;
    size_t n_draft_paths;
    // The draft context is created with the target context as its ctx_other.
    bool paired;
    // Draft model: layers on the devices (-1 = default) and ubatch (0 = the target's).
    int32_t draft_n_gpu_layers;
    uint32_t draft_n_ubatch;
};

// What llama_rs_moe_cache_fit chose. On status 0 every field is set, also when nothing changed
// (then the fields hold the values that went in).
struct llama_rs_moe_cache_fit_result {
    // The experts were put in host memory (tensor_buft_overrides[0] went from empty to set). The
    // caller adds the expert override itself.
    bool experts_on_cpu;
    size_t moe_cache_size;
    uint32_t n_batch;
    uint32_t n_ubatch;
    enum llama_load_mode load_mode;
    int32_t n_threads;
    int32_t n_threads_batch;
};

// Picks the MoE cache arguments that the caller did not set (wraps llama.cpp's
// common_moe_cache_fit). `paths` lists every file of the target model, in load order.
// `mparams` and `cparams` are read only; the choices go to `result`. Reasons for "nothing
// changed" go to stderr through llama.cpp's own log. Returns 0 = ran, 1 = bad arguments or an
// exception. This function swaps no logger, but the measurement inside does: hold the crate's
// logger lock around it.
int llama_rs_moe_cache_fit(
    const char * const * paths,
    size_t n_paths,
    const struct llama_model_params * mparams,
    const struct llama_context_params * cparams,
    const struct llama_rs_moe_cache_fit_options * options,
    struct llama_rs_moe_cache_fit_result * result);

// Checks that `pattern` compiles as a std::regex (ECMAScript), the dialect llama.cpp uses for
// tensor buffer type overrides. Returns true when it compiles. Otherwise returns false and, when
// `out_error` is not NULL, stores a message there, to be released with llama_rs_string_free.
bool llama_rs_regex_check(const char * pattern, char ** out_error);

void llama_rs_memory_breakdown_print(const struct llama_context * ctx);

// RAM that the system can give without swapping, in bytes (llama_get_memory_available in
// src/llama-ext.h): MemAvailable, or less under a cgroup memory limit. 0 when unknown.
uint64_t llama_rs_memory_available(void);

// Compatibility id of the sequence state of a context (llama_state_seq_compat_id in
// src/llama-ext.h): the sequence-state layout and the RoPE settings, not the tokens. The model
// weights and adapters are not part of it. 0 when `ctx` is NULL or on an exception.
uint64_t llama_rs_state_seq_compat_id(const struct llama_context * ctx);

// Bytes of the host tensors of `model` that are read on demand from the mapped file
// (llama_model_lazy_size in src/llama-ext.h). 0 when `model` is NULL or on an exception.
uint64_t llama_rs_model_lazy_size(const struct llama_model * model);

// Number of experts of a mixture-of-experts `model` (llama_model_n_expert in src/llama-ext.h).
// 0 for a dense model, when `model` is NULL or on an exception.
int32_t llama_rs_model_n_expert(const struct llama_model * model);

struct llama_rs_mtp_speculative * llama_rs_mtp_speculative_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min);

void llama_rs_mtp_speculative_free(struct llama_rs_mtp_speculative * spec);

llama_rs_status llama_rs_mtp_speculative_begin(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count);

llama_rs_status llama_rs_mtp_speculative_process(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * tokens,
    const llama_pos * pos,
    const bool * output,
    size_t n);

llama_rs_status llama_rs_mtp_speculative_draft(
    struct llama_rs_mtp_speculative * spec,
    llama_pos n_past,
    llama_token id_last,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count,
    llama_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count);

llama_rs_status llama_rs_mtp_speculative_accept(
    struct llama_rs_mtp_speculative * spec,
    uint16_t n_accepted);

// What a context can do when part of a sequence is removed. Mirrors
// common_context_seq_rm_type: 0 = no memory / not supported, 1 = partial sequences,
// 2 = whole sequences only, 3 = partial sequences, bounded by n_rs_seq.
// NOTE: like common_context_can_seq_rm, this clears the memory of the context, so call
// it on a fresh context.
int llama_rs_context_can_seq_rm(struct llama_context * ctx);

// Speculative state of sequence 0 (common_speculative_get_state / _set_state).
// get_state: on OK, *out_has_state tells whether the implementation holds state; when true,
// *out_data / *out_len hold a malloc'ed copy, to be released with llama_rs_string_free
// (cast to char *). When *out_has_state is false, *out_data is NULL and *out_len is 0.
llama_rs_status llama_rs_mtp_speculative_get_state(
    struct llama_rs_mtp_speculative * spec,
    bool * out_has_state,
    uint8_t ** out_data,
    size_t * out_len);

llama_rs_status llama_rs_mtp_speculative_set_state(
    struct llama_rs_mtp_speculative * spec,
    const uint8_t * data,
    size_t len);

void llama_rs_string_free(char * ptr);

#ifdef __cplusplus
}
#endif
