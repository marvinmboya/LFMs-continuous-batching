/*
 * lfm_c.cpp — torch extension binding around the pure-C LFM2-350M engine
 * (lfm-built-for-C). Replicates the exact execution graph of
 * lfm-built-for-C/model/lfm.c -> LFM2Model(), while cloning out:
 *   [0]      embeds_out                 (1, S, d_model)
 *   [1..16]  x_out after backbone i     (1, S, d_model)
 *   [17]     x_out after rms_out        (1, S, d_model)
 *   [18]     final_out (logits)         (1, S, n_vocab)
 * so test_lfm.py can compare every layer against the PyTorch LFM2350M.
 *
 * NOTE: weights are mmap()ed from the CWD-relative path files/fp32_bins/
 * (see get_path in model/init_weights.c) — run the test from the repo root.
 *
 * Only C++-safe C headers are included here (headers using 'new' as a
 * parameter name — attention/utils.h via gqa.h/gsc.h — are skipped and
 * backbone() is declared manually); the actual C engine is precompiled
 * into liblfm_engine.a by test_lfm.py and linked behind this binder.
 */
#include <torch/extension.h>
#include <vector>

extern "C" {
#include "types.h"
#include "utils.h"
#include "embed.h"
#include "rmsnorm.h"
#include "rope.h"
#include "attention/linear.h"
#include "init_weights.h"
#include "init_buffers.h"
#include "cache/init_cache.h"

/* not exposed through init_buffers.h */
void destroy_model_buffers(Buf *buf);

/* backbone.h chain includes headers that can't compile as C++ */
void backbone(
    float *x, LFM2Config *config, Weights *weights, Buf *buf, CBuf *cache_buf,
    int batch, int seq_len, int decode_start, int d_model, int k_size,
    int layer_index);
}

static LFM2Config g_cfg = {
    .n_vocab = 65536, .d_model = 1024, .d_hidden = 4608,
    .n_layers = 16, .max_seq_len = 2000, .heads = 16,
    .head_dim = 64, .kv_groups = 8, .k_size = 3,
    .theta_base = 1000000.0f, .eos_token_id = 7
};
static Weights g_weights;
static Buf g_buf;
static CBuf g_cache;
static int g_batch = 1;
static int g_seq_len = 0;
static bool g_loaded = false;

static torch::Tensor capture_from(const float *src, std::vector<int64_t> sizes) {
    return torch::from_blob(const_cast<float *>(src), sizes, torch::kFloat32).clone();
}

void free_model();

void init_model(int64_t seq_len, int64_t batch, int64_t n_threads) {
    TORCH_CHECK(seq_len >= 1 && seq_len <= g_cfg.max_seq_len,
        "seq_len must be in [1, ", g_cfg.max_seq_len, "]");
    free_model();

    if (n_threads > 0) omp_set_num_threads((int) n_threads);
    else omp_set_num_threads(get_suff_threads());

    create_weights(&g_cfg, &g_weights);
    create_model_buffers(&g_buf, &g_cfg, (int) batch, (int) seq_len);
    create_cache_buffers(&g_cache, g_cfg, (int) batch);
    compute_rope(
        g_buf.cos, g_buf.sin,
        g_cfg.max_seq_len, g_cfg.head_dim, g_cfg.theta_base);

    g_batch = (int) batch;
    g_seq_len = (int) seq_len;
    g_loaded = true;
}

std::vector<torch::Tensor> forward_model(torch::Tensor token_ids, bool capture) {
    TORCH_CHECK(g_loaded, "call init_model() first");
    TORCH_CHECK(token_ids.scalar_type() == torch::kInt32 && token_ids.is_contiguous(),
        "token_ids must be a contiguous int32 tensor");
    TORCH_CHECK(token_ids.size(0) == g_batch && token_ids.size(-1) == g_seq_len,
        "token_ids must be shaped (", g_batch, ", ", g_seq_len, "), got ",
        token_ids.sizes());

    std::vector<torch::Tensor> outs;

    compute_embeds(
        g_weights.embeds, g_buf.embeds_out,
        token_ids.data_ptr<int>(), g_seq_len, g_cfg.d_model);
    float *in = g_buf.embeds_out;
    if (capture)
        outs.push_back(capture_from(in, {g_batch, g_seq_len, g_cfg.d_model}));

    int decode_start = g_cache.cache_seq_len[2];
    for (int i = 0; i < 16; i++) {
        backbone(
            in, &g_cfg, &g_weights, &g_buf, &g_cache,
            g_batch, g_seq_len, decode_start, g_cfg.d_model, g_cfg.k_size, i);
        in = g_buf.x_out;
        if (capture)
            outs.push_back(capture_from(in, {g_batch, g_seq_len, g_cfg.d_model}));
    }

    compute_rms_norm(in, g_weights.rms_out,
        g_batch * g_seq_len * g_cfg.d_model, g_cfg.d_model);
    if (capture)
        outs.push_back(capture_from(in, {g_batch, g_seq_len, g_cfg.d_model}));

    matmul(in, g_weights.lin_out, g_buf.final_out,
        g_batch, g_seq_len, g_cfg.d_model, g_cfg.n_vocab);
    outs.push_back(
        capture_from(g_buf.final_out, {g_batch, g_seq_len, g_cfg.n_vocab}));

    return outs;
}

void reset_cache() {
    TORCH_CHECK(g_loaded, "call init_model() first");
    destroy_cache_buffers(&g_cache);
    create_cache_buffers(&g_cache, g_cfg, g_batch);
}

void free_model() {
    if (!g_loaded) return;
    destroy_cache_buffers(&g_cache);
    destroy_model_buffers(&g_buf);
    destroy_weights(&g_weights);
    g_loaded = false;
}

std::vector<torch::Tensor> rope_tables(int64_t n_pos) {
    TORCH_CHECK(g_loaded, "call init_model() first");
    int64_t half_dim = g_cfg.head_dim / 2;
    if (n_pos < 0 || n_pos > g_cfg.max_seq_len) n_pos = g_cfg.max_seq_len;
    return {
        capture_from(g_buf.cos, {n_pos, half_dim}),
        capture_from(g_buf.sin, {n_pos, half_dim}),
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_model", &init_model, "alloc weights/buffers/cache + rope tables",
        py::arg("seq_len"), py::arg("batch") = 1, py::arg("n_threads") = 0);
    m.def("forward_model", &forward_model,
        "run the C LFM2 forward pass; returns [embed, layer0..15, norm_out, logits]",
        py::arg("token_ids"), py::arg("capture") = true);
    m.def("reset_cache", &reset_cache, "zero out kv + conv caches");
    m.def("free_model", &free_model, "release everything");
    m.def("rope_tables", &rope_tables, "cloned (cos, sin) rope tables", py::arg("n_pos") = -1);
}
