// Kanana-2-o 비전 인코더를 GGUF(kanana_vis_gguf.py)에서 읽어 ggml(CPU)로 계산. onnxruntime 불필요.
// 입력: pixel_values [gh*gw, 1536] (Qwen2-VL 패치·2x2 병합 순서, 앱 Java/HF processor 와 같음)
// 출력: [gh*gw/4, 1280] 이미지 임베딩
// cpu_chat.c 와 vis_gguf.c 가 같이 씀 (헤더 안에 구현, static).
#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    struct ggml_tensor *ln1, *ln2, *qn, *kn, *wq, *wk, *wv, *wo, *wg, *fg, *fu, *fd;
    int swa;
} visg_layer;

typedef struct {
    struct gguf_context *g; struct ggml_context *w;
    int n_layer, D, F, H, HK, HD, win, P, M, n_pos_side, out_D;
    float eps, base, base_swa, mscale;
    struct ggml_tensor *pe_w, *pe_b, *pos, *mn_w, *mn_b, *f1_w, *f1_b, *f2_w, *f2_b;
    visg_layer L[64];
    ggml_backend_t be; ggml_gallocr_t ga; int threads;
} visg;

static struct ggml_tensor *visg_t(visg *m, const char *n) {
    struct ggml_tensor *t = ggml_get_tensor(m->w, n);
    if (!t) fprintf(stderr, "visg: no tensor %s\n", n);
    return t;
}
static uint32_t visg_u(visg *m, const char *k) { int64_t i = gguf_find_key(m->g, k); return i < 0 ? 0 : gguf_get_val_u32(m->g, i); }
static float visg_f(visg *m, const char *k, float d) { int64_t i = gguf_find_key(m->g, k); return i < 0 ? d : gguf_get_val_f32(m->g, i); }

static visg *visg_load(const char *path, int threads) {
    // path 는 비전 전용 GGUF(vis.gguf) 또는 텍스트+비전 단일 GGUF(model.gguf). v.* 텐서만 메모리로 읽음
    visg *m = (visg *)calloc(1, sizeof(visg));
    struct ggml_context *meta = NULL;
    struct gguf_init_params ip = { true, &meta };
    m->g = gguf_init_from_file(path, ip);
    if (!m->g) { free(m); return NULL; }
    {
        size_t need = 0; int nv = 0;
        for (struct ggml_tensor *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t))
            if (!strncmp(t->name, "v.", 2)) { need += GGML_PAD(ggml_nbytes(t), GGML_MEM_ALIGN); nv++; }
        struct ggml_init_params wp = { need + (size_t)(nv + 8) * ggml_tensor_overhead(), NULL, false };
        m->w = ggml_init(wp);
        FILE *f = fopen(path, "rb"); if (!f || !nv) { fprintf(stderr, "visg: no vision tensors in %s\n", path); return NULL; }
        size_t off0 = gguf_get_data_offset(m->g);
        for (struct ggml_tensor *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
            if (strncmp(t->name, "v.", 2)) continue;
            struct ggml_tensor *d = ggml_dup_tensor(m->w, t); ggml_set_name(d, t->name);
            size_t off = off0 + gguf_get_tensor_offset(m->g, gguf_find_tensor(m->g, t->name));
            if (fseeko(f, (off_t)off, SEEK_SET) || fread(d->data, 1, ggml_nbytes(d), f) != ggml_nbytes(d)) { fprintf(stderr, "visg: read fail %s\n", t->name); fclose(f); return NULL; }
        }
        fclose(f); ggml_free(meta);
    }
#define A "kanana2o_vision."
    m->n_layer = visg_u(m, A "block_count"); m->D = visg_u(m, A "embedding_length"); m->F = visg_u(m, A "feed_forward_length");
    m->H = visg_u(m, A "attention.head_count"); m->HK = visg_u(m, A "attention.head_count_kv"); m->HD = visg_u(m, A "attention.key_length");
    m->win = visg_u(m, A "attention.sliding_window"); m->P = visg_u(m, A "patch_size"); m->M = visg_u(m, A "spatial_merge_size");
    m->n_pos_side = (int)lrint(sqrt((double)visg_u(m, A "num_position_embeddings"))); m->out_D = visg_u(m, A "out_embedding_length");
    m->eps = visg_f(m, A "attention.layer_norm_rms_epsilon", 1e-6f); m->base = visg_f(m, A "rope.freq_base", 10000.f);
    m->base_swa = visg_f(m, A "rope.freq_base_swa", 10000.f); m->mscale = visg_f(m, A "rope.attn_factor", 1.f);
    int64_t ki = gguf_find_key(m->g, A "attention.sliding_window_pattern");
    const int8_t *pat = ki < 0 ? NULL : (const int8_t *)gguf_get_arr_data(m->g, ki);
#undef A
    if (m->n_layer <= 0 || m->n_layer > 64) { fprintf(stderr, "visg: bad n_layer %d\n", m->n_layer); return NULL; }
    m->pe_w = visg_t(m, "v.patch_embd.weight"); m->pe_b = visg_t(m, "v.patch_embd.bias"); m->pos = visg_t(m, "v.pos_embd");
    m->mn_w = visg_t(m, "v.merger.norm.weight"); m->mn_b = visg_t(m, "v.merger.norm.bias");
    m->f1_w = visg_t(m, "v.merger.fc1.weight"); m->f1_b = visg_t(m, "v.merger.fc1.bias");
    m->f2_w = visg_t(m, "v.merger.fc2.weight"); m->f2_b = visg_t(m, "v.merger.fc2.bias");
    char n[96];
    for (int i = 0; i < m->n_layer; i++) {
        visg_layer *l = &m->L[i];
#define T(f, s) snprintf(n, sizeof n, "v.blk.%d." s ".weight", i); l->f = visg_t(m, n); if (!l->f) return NULL;
        T(ln1, "ln1") T(ln2, "ln2") T(qn, "attn_q_norm") T(kn, "attn_k_norm") T(wq, "attn_q") T(wk, "attn_k") T(wv, "attn_v")
        T(wo, "attn_out") T(wg, "attn_gate") T(fg, "ffn_gate") T(fu, "ffn_up") T(fd, "ffn_down")
#undef T
        l->swa = pat ? pat[i] : 0;
    }
    if (!m->pe_w || !m->pe_b || !m->pos || !m->mn_w || !m->f1_w || !m->f2_w) return NULL;
    m->be = ggml_backend_cpu_init(); m->threads = threads; ggml_backend_cpu_set_n_threads(m->be, threads);
    m->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->be));
    return m;
}

// HF image_position_tables 와 같은 계산: 48x48 위치 임베딩을 gh x gw 로 bilinear(align_corners) 보간, 2x2 병합 순서
static void visg_pos(visg *m, int gh, int gw, float *pe, int32_t *rows, int32_t *cols) {
    const int S = m->n_pos_side, D = m->D, M = m->M; const float *tab = (const float *)m->pos->data;
    int k = 0;
    for (int bh = 0; bh < gh / M; bh++) for (int bw = 0; bw < gw / M; bw++) for (int ih = 0; ih < M; ih++) for (int iw = 0; iw < M; iw++, k++) {
        int r = bh * M + ih, c = bw * M + iw;
        float hy = gh > 1 ? (float)(S - 1) * r / (gh - 1) : 0.f, wx = gw > 1 ? (float)(S - 1) * c / (gw - 1) : 0.f;
        int h0 = (int)hy, w0 = (int)wx, h1 = h0 + 1 < S ? h0 + 1 : S - 1, w1 = w0 + 1 < S ? w0 + 1 : S - 1;
        float dh = hy - h0, dw = wx - w0;
        const float *a = tab + (size_t)(h0 * S + w0) * D, *b = tab + (size_t)(h0 * S + w1) * D, *c2 = tab + (size_t)(h1 * S + w0) * D, *d = tab + (size_t)(h1 * S + w1) * D;
        float wa = (1 - dh) * (1 - dw), wb = (1 - dh) * dw, wc = dh * (1 - dw), wd = dh * dw;
        for (int j = 0; j < D; j++) pe[(size_t)k * D + j] = a[j] * wa + b[j] * wb + c2[j] * wc + d[j] * wd;
        rows[k] = r; cols[k] = c;
    }
}

// pv: [n,1536] → out: [n/4, out_D]. 반환 0 = 성공
static int visg_encode(visg *m, const float *pv, int gh, int gw, float *out) {
    const int n = gh * gw, D = m->D, HD = m->HD, H = m->H, HK = m->HK, M = m->M;
    if (gh % M || gw % M) return -1;
    if (n > m->win / 2 + 1) return -2;   // sliding 창(좌 511·우 512) 안에 다 들어가는 크기만 (224px = 196 패치)
    const int pw = (int)m->pe_w->ne[0];
    size_t meta = ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(8192, false);
    struct ggml_init_params cp = { meta, NULL, true };
    struct ggml_context *c = ggml_init(cp);
    struct ggml_tensor *x_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, pw, n); ggml_set_input(x_in);
    struct ggml_tensor *pe_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, n); ggml_set_input(pe_in);
    struct ggml_tensor *pos_in = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n); ggml_set_input(pos_in);
    struct ggml_tensor *x = ggml_add(c, ggml_add(c, ggml_mul_mat(c, m->pe_w, x_in), m->pe_b), pe_in);
    int sec[4] = { HD / 4, HD / 4, 0, 0 };
    const float kq_scale = 1.f / sqrtf((float)HD);
    for (int il = 0; il < m->n_layer; il++) {
        visg_layer *l = &m->L[il];
        struct ggml_tensor *h = ggml_mul(c, ggml_rms_norm(c, x, m->eps), l->ln1);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, l->wq, h), HD, H, n);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, l->wk, h), HD, HK, n);
        struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, l->wv, h), HD, HK, n);
        q = ggml_mul(c, ggml_rms_norm(c, q, m->eps), l->qn);
        k = ggml_mul(c, ggml_rms_norm(c, k, m->eps), l->kn);
        float base = l->swa ? m->base_swa : m->base, ms = l->swa ? 1.f : m->mscale;
        q = ggml_rope_multi(c, q, pos_in, NULL, HD / 2, sec, GGML_ROPE_TYPE_VISION, 32768, base, 1.f, 0.f, ms, 32.f, 1.f);
        k = ggml_rope_multi(c, k, pos_in, NULL, HD / 2, sec, GGML_ROPE_TYPE_VISION, 32768, base, 1.f, 0.f, ms, 32.f, 1.f);
        q = ggml_permute(c, q, 0, 2, 1, 3);                                   // [HD, n, H]
        k = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));                     // [HD, n, HK]
        struct ggml_tensor *vt = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3)); // [n, HD, HK]
        struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), NULL, kq_scale, 0.f); // [n_k, n_q, H] (GQA: q헤드 h → kv h/(H/HK))
        struct ggml_tensor *o = ggml_mul_mat(c, vt, kq);                       // [HD, n, H]
        o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));                     // [HD, H, n]
        o = ggml_reshape_2d(c, o, HD * H, n);
        o = ggml_mul(c, o, ggml_sigmoid(c, ggml_mul_mat(c, l->wg, h)));       // gated attention
        x = ggml_add(c, x, ggml_mul_mat(c, l->wo, o));
        h = ggml_mul(c, ggml_rms_norm(c, x, m->eps), l->ln2);
        struct ggml_tensor *f = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, l->fg, h)), ggml_mul_mat(c, l->fu, h));
        x = ggml_add(c, x, ggml_mul_mat(c, l->fd, f));
    }
    x = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), m->mn_w), m->mn_b);  // merger LayerNorm
    x = ggml_reshape_2d(c, ggml_cont(c, x), D * M * M, n / (M * M));
    x = ggml_add(c, ggml_mul_mat(c, m->f1_w, x), m->f1_b);
    x = ggml_gelu_erf(c, x);
    x = ggml_add(c, ggml_mul_mat(c, m->f2_w, x), m->f2_b);
    ggml_set_output(x);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 8192, false);
    ggml_build_forward_expand(gf, x);
    if (!ggml_gallocr_alloc_graph(m->ga, gf)) { ggml_free(c); return -3; }
    float *pe = (float *)malloc((size_t)n * D * 4); int32_t *pos = (int32_t *)calloc(4 * n, 4);
    visg_pos(m, gh, gw, pe, pos, pos + n);   // pos[0..n)=행, pos[n..2n)=열 (rope vision: 앞 HD/4 쌍=행, 다음 HD/4 쌍=열)
    ggml_backend_tensor_set(x_in, pv, 0, (size_t)n * pw * 4);
    ggml_backend_tensor_set(pe_in, pe, 0, (size_t)n * D * 4);
    ggml_backend_tensor_set(pos_in, pos, 0, (size_t)4 * n * 4);
    free(pe); free(pos);
    int rc = ggml_backend_graph_compute(m->be, gf) == GGML_STATUS_SUCCESS ? 0 : -4;
    if (!rc) ggml_backend_tensor_get(x, out, 0, (size_t)(n / (M * M)) * m->out_D * 4);
    ggml_free(c);
    return rc;
}
