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
// and whether it shares the main model's weights (true for an MTP context).
struct llama_rs_fit_extra {
    const char * const * paths;
    size_t n_paths;
    bool shares_model;
    struct llama_model_params mparams;
    struct llama_context_params cparams;
};

// Fit model/context params to device memory (wraps llama.cpp's common_fit_params).
// `paths` lists every file of the model, in load order. `extra` is optional (may be NULL).
// `tensor_buft_overrides` is the writable output buffer; entries already set on `mparams` are
// the caller's responsibility to place at its front. Returns common_params_fit_status as an
// int: 0 = success, 1 = failure, 2 = error.
// `auto_moe_cache` lets the fit size the MoE expert cache (llama.cpp's `--moe-cache-mib auto`): it
// then sets `cparams->moe_cache_size`, which must be 0 on entry, to the size it picked (0 when it
// found no room for a cache).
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
    bool auto_moe_cache,
    enum ggml_log_level log_level);

// Checks that `pattern` compiles as a std::regex (ECMAScript), the dialect llama.cpp uses for
// tensor buffer type overrides. Returns true when it compiles. Otherwise returns false and, when
// `out_error` is not NULL, stores a message there, to be released with llama_rs_string_free.
bool llama_rs_regex_check(const char * pattern, char ** out_error);

void llama_rs_memory_breakdown_print(const struct llama_context * ctx);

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
