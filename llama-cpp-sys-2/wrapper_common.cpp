#include "wrapper_common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <regex>
#include <string>
#include <stdint.h>
#include <vector>

#include "llama.cpp/common/common.h"
#include "llama.cpp/common/fit.h"
#include "llama.cpp/common/json.h"
#include "llama.cpp/common/json-schema-to-grammar.h"
#include "llama.cpp/common/log.h"
#include "llama.cpp/common/speculative.h"
#include "llama.cpp/include/llama.h"
// Staging header of llama.cpp: C++ linkage, may break between releases.
#include "llama.cpp/src/llama-ext.h"
#include "wrapper_utils.h"

extern "C" llama_rs_status llama_rs_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar) {
    if (!schema_json || !out_grammar) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_grammar = nullptr;
    try {
        const auto schema = common_json::parse(schema_json);
        const auto grammar = json_schema_to_grammar(schema, force_gbnf);
        *out_grammar = llama_rs_dup_string(grammar);
        return *out_grammar ? LLAMA_RS_STATUS_OK : LLAMA_RS_STATUS_ALLOCATION_FAILED;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" void llama_rs_string_free(char * ptr) {
    if (ptr) {
        std::free(ptr);
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root) {
    try {
        return llama_sampler_init_grammar(vocab, grammar_str, grammar_root);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar_lazy(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        std::vector<std::string> trigger_patterns;
        trigger_patterns.reserve(num_trigger_words);
        for (size_t i = 0; i < num_trigger_words; ++i) {
            const char * word = trigger_words ? trigger_words[i] : nullptr;
            if (word && word[0] != '\0') {
                trigger_patterns.push_back(regex_escape(word));
            }
        }
        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & pattern : trigger_patterns) {
            trigger_patterns_c.push_back(pattern.c_str());
        }
        return llama_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns_c.data(),
            trigger_patterns_c.size(),
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        return llama_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns,
            num_trigger_patterns,
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" llama_rs_status llama_rs_sampler_accept(struct llama_sampler * sampler, llama_token token) {
    if (!sampler) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    try {
        llama_sampler_accept(sampler, token);
        return LLAMA_RS_STATUS_OK;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

// Wraps llama.cpp's common_fit_params (a C++ symbol in libcommon).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
extern "C" int llama_rs_fit_params(
    const char * const * paths,
    size_t n_paths,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    const struct llama_rs_fit_extra * extra,
    enum ggml_log_level log_level) {
    try {
        if (!paths || n_paths == 0 || !mparams || !cparams) {
            return static_cast<int>(COMMON_PARAMS_FIT_STATUS_ERROR);
        }
        std::vector<std::string> paths_model;
        paths_model.reserve(n_paths);
        for (size_t i = 0; i < n_paths; ++i) {
            paths_model.emplace_back(paths[i] ? paths[i] : "");
        }

        // common_fit_extra_model points at (and may adjust) its own copies of the params.
        std::vector<std::string> paths_extra;
        llama_model_params mparams_extra{};
        llama_context_params cparams_extra{};
        common_fit_extra_model extra_model{};
        if (extra) {
            for (size_t i = 0; i < extra->n_paths; ++i) {
                paths_extra.emplace_back(extra->paths && extra->paths[i] ? extra->paths[i] : "");
            }
            mparams_extra = extra->mparams;
            cparams_extra = extra->cparams;
            extra_model.paths_model  = paths_extra;
            extra_model.mparams      = &mparams_extra;
            extra_model.cparams      = &cparams_extra;
            extra_model.shares_model = extra->shares_model;
            extra_model.shares_compute = extra->shares_compute;
        }

        return static_cast<int>(common_fit_params(
            paths_model,
            mparams,
            cparams,
            tensor_split,
            tensor_buft_overrides,
            margins,
            n_ctx_min,
            extra ? &extra_model : nullptr,
            log_level));
    } catch (...) {
        return static_cast<int>(COMMON_PARAMS_FIT_STATUS_ERROR);
    }
}

// Wraps llama.cpp's common_moe_cache_fit (a C++ symbol in libcommon).
//
// common_moe_cache_fit works on a common_params, so this builds one from the raw model and
// context params: it is the inverse of common_model_params_to_llama and
// common_context_params_to_llama (common/common.cpp), whose assignments it mirrors. A later
// pin must be checked against those two functions. The mapping (common_params <- source):
//
//   model.path, model.shards              <- paths[0], paths[1..]
//   devices                               <- mparams.devices, up to and including the null entry
//   n_gpu_layers, main_gpu, split_mode,
//   load_mode, lazy_mode, check_tensors,
//   no_host, load_mtp                     <- the same mparams fields
//   no_extra_bufts                        <- !mparams.use_extra_bufts
//   tensor_split                          <- mparams.tensor_split, when not null
//   kv_overrides, tensor_buft_overrides   <- copied with their terminator; empty when null
//   n_ctx, n_batch, n_ubatch,
//   n_outputs_max, n_outputs_max_per_seq,
//   rope_scaling_type, rope_freq_base, rope_freq_scale, yarn_ext_factor, yarn_attn_factor,
//   yarn_beta_fast, yarn_beta_slow, yarn_orig_ctx, pooling_type, attention_type,
//   flash_attn_type, swa_full, kv_unified, cache_type_k/v (type_k/v),
//   moe_cache_size, moe_cache_cpu_share   <- the same cparams fields
//   n_parallel                            <- cparams.n_seq_max
//   cpuparams.n_threads                   <- cparams.n_threads
//   cpuparams_batch.n_threads             <- cparams.n_threads_batch
//   embedding, no_kv_offload,
//   no_op_offload, no_perf                <- embeddings, !offload_kqv, !op_offload, no_perf
//   fit_params, fit_params_target,
//   verbosity, moe_cache_fit_keep,
//   speculative                           <- the options struct
//
// Not carried, on purpose: model.progress / load_progress_callback (it must not fire during the
// measurement loads), cb_eval, the abort callback, the samplers, ctx_other, vocab_only,
// no_alloc, ctx_type, and n_rs_seq (upstream derives it from the speculative types, so a
// caller's own n_rs_seq on the target is not measured). cparams.n_ubatch / n_batch go through
// unchanged; whether they count as set is decided by the keep flags below.
extern "C" int llama_rs_moe_cache_fit(
    const char * const * paths,
    size_t n_paths,
    const struct llama_model_params * mparams,
    const struct llama_context_params * cparams,
    const struct llama_rs_moe_cache_fit_options * options,
    struct llama_rs_moe_cache_fit_result * result) {
    try {
        if (!paths || n_paths == 0 || !mparams || !cparams || !options || !result) {
            return 1;
        }
        if (options->draft_kind == LLAMA_RS_MOE_CACHE_FIT_DRAFT_MODEL &&
            (!options->draft_paths || options->n_draft_paths == 0)) {
            return 1;
        }

        common_params params;

        params.model.path = paths[0] ? paths[0] : "";
        for (size_t i = 1; i < n_paths; ++i) {
            params.model.shards.emplace_back(paths[i] ? paths[i] : "");
        }

        if (mparams->devices) {
            for (ggml_backend_dev_t * d = mparams->devices; ; ++d) {
                params.devices.push_back(*d);
                if (*d == nullptr) {
                    break;
                }
            }
        }
        params.n_gpu_layers  = mparams->n_gpu_layers;
        params.main_gpu      = mparams->main_gpu;
        params.split_mode    = mparams->split_mode;
        params.load_mode     = mparams->load_mode;
        params.lazy_mode     = mparams->lazy_mode;
        params.check_tensors = mparams->check_tensors;
        params.no_extra_bufts = !mparams->use_extra_bufts;
        params.no_host       = mparams->no_host;
        params.load_mtp      = mparams->load_mtp;
        if (mparams->tensor_split) {
            const size_t n_split = std::min<size_t>(llama_max_devices(), sizeof(params.tensor_split) / sizeof(float));
            std::memcpy(params.tensor_split, mparams->tensor_split, n_split * sizeof(float));
        }
        if (mparams->kv_overrides) {
            for (const llama_model_kv_override * o = mparams->kv_overrides; ; ++o) {
                params.kv_overrides.push_back(*o);
                if (o->key[0] == 0) {
                    break;
                }
            }
        }
        if (mparams->tensor_buft_overrides) {
            for (const llama_model_tensor_buft_override * o = mparams->tensor_buft_overrides; ; ++o) {
                params.tensor_buft_overrides.push_back(*o);
                if (o->pattern == nullptr) {
                    break;
                }
            }
        }

        params.n_ctx                  = (int32_t) cparams->n_ctx;
        params.n_batch                = (int32_t) cparams->n_batch;
        params.n_ubatch               = (int32_t) cparams->n_ubatch;
        params.n_parallel             = (int32_t) cparams->n_seq_max;
        params.n_outputs_max          = (int32_t) cparams->n_outputs_max;
        params.n_outputs_max_per_seq  = (int32_t) cparams->n_outputs_max_per_seq;
        params.cpuparams.n_threads       = cparams->n_threads;
        params.cpuparams_batch.n_threads = cparams->n_threads_batch;
        params.embedding         = cparams->embeddings;
        params.rope_scaling_type = cparams->rope_scaling_type;
        params.rope_freq_base    = cparams->rope_freq_base;
        params.rope_freq_scale   = cparams->rope_freq_scale;
        params.yarn_ext_factor   = cparams->yarn_ext_factor;
        params.yarn_attn_factor  = cparams->yarn_attn_factor;
        params.yarn_beta_fast    = cparams->yarn_beta_fast;
        params.yarn_beta_slow    = cparams->yarn_beta_slow;
        params.yarn_orig_ctx     = (int32_t) cparams->yarn_orig_ctx;
        params.pooling_type      = cparams->pooling_type;
        params.attention_type    = cparams->attention_type;
        params.flash_attn_type   = cparams->flash_attn_type;
        params.no_kv_offload     = !cparams->offload_kqv;
        params.no_perf           = cparams->no_perf;
        params.no_op_offload     = !cparams->op_offload;
        params.swa_full          = cparams->swa_full;
        params.kv_unified        = cparams->kv_unified;
        params.cache_type_k      = cparams->type_k;
        params.cache_type_v      = cparams->type_v;
        params.moe_cache_size      = cparams->moe_cache_size;
        params.moe_cache_cpu_share = cparams->moe_cache_cpu_share;

        // The fit options.
        params.fit_params = options->fit_after;
        params.verbosity  = options->verbose ? LOG_LEVEL_DEBUG : LOG_LEVEL_INFO;
        if (options->n_margins > 0 && options->margins) {
            for (size_t i = 0; i < params.fit_params_target.size(); ++i) {
                params.fit_params_target[i] = options->margins[std::min(i, options->n_margins - 1)];
            }
        }

        // What counts as set by the caller (design D4). The defaults are read at call time.
        const llama_context_params cdef = llama_context_default_params();
        auto & keep = params.moe_cache_fit_keep;
        keep.load_mode     = options->keep_load_mode     || mparams->load_mode != LLAMA_LOAD_MODE_AUTO;
        keep.threads       = options->keep_threads       || cparams->n_threads != cdef.n_threads;
        keep.threads_batch = options->keep_threads_batch || cparams->n_threads_batch != cdef.n_threads_batch;
        keep.n_ubatch      = options->keep_ubatch;
        keep.n_batch       = options->keep_batch;
        keep.cpu_share     = cparams->moe_cache_cpu_share != 0.0f;

        // The draft (design D6). Everything else of the draft follows the target.
        if (options->draft_kind == LLAMA_RS_MOE_CACHE_FIT_DRAFT_MTP) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        } else if (options->draft_kind == LLAMA_RS_MOE_CACHE_FIT_DRAFT_MODEL) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
            auto & draft = params.speculative.draft;
            draft.mparams.path = options->draft_paths[0] ? options->draft_paths[0] : "";
            for (size_t i = 1; i < options->n_draft_paths; ++i) {
                draft.mparams.shards.emplace_back(options->draft_paths[i] ? options->draft_paths[i] : "");
            }
        } else if (options->draft_kind != LLAMA_RS_MOE_CACHE_FIT_DRAFT_NONE) {
            return 1;
        }
        if (options->draft_kind != LLAMA_RS_MOE_CACHE_FIT_DRAFT_NONE) {
            params.speculative.draft.ctx_paired   = options->paired;
            params.speculative.draft.n_gpu_layers = options->draft_n_gpu_layers;
            params.speculative.draft.n_ubatch     = (int32_t) options->draft_n_ubatch;
        }

        const bool placement_before = !params.tensor_buft_overrides.empty() &&
            params.tensor_buft_overrides[0].pattern != nullptr;

        params.moe_cache_fit = true;
        common_moe_cache_fit(params);

        const bool placement_after = !params.tensor_buft_overrides.empty() &&
            params.tensor_buft_overrides[0].pattern != nullptr;

        result->experts_on_cpu  = !placement_before && placement_after;
        result->moe_cache_size  = params.moe_cache_size;
        result->n_batch         = (uint32_t) params.n_batch;
        result->n_ubatch        = (uint32_t) params.n_ubatch;
        result->load_mode       = params.load_mode;
        result->n_threads       = params.cpuparams.n_threads;
        // The same rule as common_context_params_to_llama: -1 follows n_threads.
        result->n_threads_batch = params.cpuparams_batch.n_threads == -1 ?
            params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" bool llama_rs_regex_check(const char * pattern, char ** out_error) {
    if (out_error) {
        *out_error = nullptr;
    }
    if (!pattern) {
        if (out_error) {
            *out_error = llama_rs_dup_string("null pattern");
        }
        return false;
    }
    try {
        std::regex re(pattern);
        (void) re;
        return true;
    } catch (const std::regex_error & e) {
        if (out_error) {
            *out_error = llama_rs_dup_string(e.what());
        }
        return false;
    } catch (...) {
        if (out_error) {
            *out_error = llama_rs_dup_string("invalid regular expression");
        }
        return false;
    }
}

extern "C" void llama_rs_memory_breakdown_print(const struct llama_context * ctx) {
    common_memory_breakdown_print(ctx);
}

extern "C" uint64_t llama_rs_memory_available(void) {
    try {
        return static_cast<uint64_t>(llama_get_memory_available());
    } catch (...) {
        return 0;
    }
}

extern "C" uint64_t llama_rs_state_seq_compat_id(const struct llama_context * ctx) {
    if (!ctx) {
        return 0;
    }
    try {
        return llama_state_seq_compat_id(ctx);
    } catch (...) {
        return 0;
    }
}

extern "C" uint64_t llama_rs_model_lazy_size(const struct llama_model * model) {
    if (!model) {
        return 0;
    }
    try {
        return static_cast<uint64_t>(llama_model_lazy_size(model));
    } catch (...) {
        return 0;
    }
}

extern "C" int32_t llama_rs_model_n_expert(const struct llama_model * model) {
    if (!model) {
        return 0;
    }
    try {
        return llama_model_n_expert(model);
    } catch (...) {
        return 0;
    }
}

struct llama_rs_mtp_speculative {
    common_params_speculative params;
    common_speculative * spec = nullptr;
    common_batch batch;
    std::vector<llama_token> prompt;
    std::vector<llama_token> draft;
    size_t last_draft_len = 0;
    bool draft_pending = false;
};

static constexpr llama_seq_id LLAMA_RS_MTP_SEQ_ID = 0;

static void llama_rs_assign_tokens(
    std::vector<llama_token> & dst,
    const llama_token * tokens,
    size_t count) {
    if (count == 0) {
        dst.clear();
        return;
    }
    dst.assign(tokens, tokens + count);
}

extern "C" struct llama_rs_mtp_speculative * llama_rs_mtp_speculative_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min) {
    if (!ctx_tgt || !ctx_dft || n_max <= 0 || n_min < 0 || n_min > n_max) {
        return nullptr;
    }

    try {
        auto wrapper = std::make_unique<llama_rs_mtp_speculative>();
        wrapper->params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        wrapper->params.draft.ctx_tgt = ctx_tgt;
        wrapper->params.draft.ctx_dft = ctx_dft;
        wrapper->params.draft.n_max = n_max;
        wrapper->params.draft.n_min = n_min;
        wrapper->params.draft.p_min = p_min;
        wrapper->batch = common_batch(ctx_tgt);

        wrapper->spec = common_speculative_init(wrapper->params, 1);
        if (!wrapper->spec) {
            return nullptr;
        }

        return wrapper.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void llama_rs_mtp_speculative_free(struct llama_rs_mtp_speculative * spec) {
    if (!spec) {
        return;
    }
    if (spec->spec) {
        common_speculative_free(spec->spec);
        spec->spec = nullptr;
    }
    delete spec;
}

extern "C" llama_rs_status llama_rs_mtp_speculative_begin(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0)) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        llama_rs_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        common_speculative_begin(spec->spec, LLAMA_RS_MTP_SEQ_ID, spec->prompt);
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_process(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * tokens,
    const llama_pos * pos,
    const bool * output,
    size_t n) {
    if (!spec || !spec->spec || !tokens || !pos || !output || n == 0) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        spec->batch.clear();
        for (size_t k = 0; k < n; ++k) {
            spec->batch.add(tokens[k], pos[k], LLAMA_RS_MTP_SEQ_ID, output[k]);
        }
        return common_speculative_process(spec->spec, spec->batch)
            ? LLAMA_RS_STATUS_OK
            : LLAMA_RS_STATUS_EXCEPTION;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_draft(
    struct llama_rs_mtp_speculative * spec,
    llama_pos n_past,
    llama_token id_last,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count,
    llama_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0) ||
        !out_tokens_count || n_past < 0) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        if (spec->draft_pending) {
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        llama_rs_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->draft.clear();
        spec->last_draft_len = 0;

        auto & params = common_speculative_get_draft_params(spec->spec, LLAMA_RS_MTP_SEQ_ID);
        params = {
            true,
            spec->params.draft.n_max,
            n_past,
            id_last,
            &spec->prompt,
            &spec->draft,
        };

        common_speculative_draft(spec->spec);

        *out_tokens_count = spec->draft.size();
        if (spec->draft.size() > out_tokens_capacity) {
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
        if (!spec->draft.empty() && !out_tokens) {
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        if (!spec->draft.empty()) {
            std::memcpy(out_tokens, spec->draft.data(), spec->draft.size() * sizeof(llama_token));
        }
        spec->last_draft_len = spec->draft.size();
        spec->draft_pending = !spec->draft.empty();
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_accept(
    struct llama_rs_mtp_speculative * spec,
    uint16_t n_accepted) {
    if (!spec || !spec->spec) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    if (!spec->draft_pending || n_accepted > spec->last_draft_len) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        common_speculative_accept(spec->spec, LLAMA_RS_MTP_SEQ_ID, n_accepted);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" int llama_rs_context_can_seq_rm(struct llama_context * ctx) {
    if (!ctx) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }
    try {
        return (int) common_context_can_seq_rm(ctx);
    } catch (...) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_get_state(
    struct llama_rs_mtp_speculative * spec,
    bool * out_has_state,
    uint8_t ** out_data,
    size_t * out_len) {
    if (!spec || !spec->spec || !out_has_state || !out_data || !out_len) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    *out_has_state = false;
    *out_data = nullptr;
    *out_len = 0;

    try {
        std::vector<uint8_t> data;
        if (!common_speculative_get_state(spec->spec, LLAMA_RS_MTP_SEQ_ID, data)) {
            return LLAMA_RS_STATUS_OK;
        }
        *out_has_state = true;
        if (!data.empty()) {
            auto * buf = static_cast<uint8_t *>(std::malloc(data.size()));
            if (!buf) {
                *out_has_state = false;
                return LLAMA_RS_STATUS_ALLOCATION_FAILED;
            }
            std::memcpy(buf, data.data(), data.size());
            *out_data = buf;
            *out_len = data.size();
        }
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_set_state(
    struct llama_rs_mtp_speculative * spec,
    const uint8_t * data,
    size_t len) {
    if (!spec || !spec->spec || (!data && len > 0)) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        std::vector<uint8_t> bytes;
        if (len > 0) {
            bytes.assign(data, data + len);
        }
        common_speculative_set_state(spec->spec, LLAMA_RS_MTP_SEQ_ID, bytes);
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

