// Kanana-2-o-1.3B text decoder on T527 NPU (VIPLite v1.13, Android /vendor/lib64).
// 64 NBs (32 x ATT + MLP) loaded once; residual / RMSNorm / lm_head / argmax on ARM fp32.
// KV cache lives directly in each layer's ATT NB input buffers (quantized), mask too.
// usage: kanana_runner <dir> <prompts.bin> <out.txt> [start_idx] [max_new]
//   <dir>/blocks.txt  : 64 lines "name path nin roles... nout roles..."
//   <dir>/host.bin    : header + norms + rope tables + prefix K/V + fp16 embedding
#ifdef KORT
#include "vip_ort.h"   // NPU 대신 onnxruntime(CPU)으로 같은 QDQ 블록 실행 (vip_ort.c)
#else
#include <vip_lite.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
typedef __fp16 f16_t;
#else
typedef _Float16 f16_t;   // PC(x86) 빌드: KORT 로 정확도 확인용
#endif
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <signal.h>
#include <unistd.h>

#define MAXIO 8
enum { R_H = 0, R_COS, R_SIN, R_PK, R_PV, R_MASK };
enum { O_MAIN = 0, O_K, O_V };

typedef struct {
    vip_network net;
    int nin, nout, inrole[MAXIO], outrole[MAXIO];
    vip_buffer in[MAXIO], out[MAXIO];
    vip_buffer_create_params_t ip[MAXIO], op[MAXIO];
    void *inp[MAXIO], *outp[MAXIO];
    uint32_t inbytes[MAXIO], outbytes[MAXIO];
    char name[32];
} blk_t;

static int V, D, NL, CTX, PFX, HD, NKV, HALF;
static int TT = 1;   // rows per NB call (1 = single-token NBs; >1 = T-token NBs, auto-detected from the ATT h input)
static float EPS;
static int EOS[4] = {128010, 128001, -1, -1};   // host.bin hdr[9..12] (0 = Kanana 기본값)
static int is_eos(int t) { for (int i = 0; i < 4; i++) if (EOS[i] >= 0 && t == EOS[i]) return 1; return 0; }
static float *normw, *win, *wpost, *rcos, *rsin, *pfxK, *pfxV;
static f16_t *emb;
static blk_t B[64];
static blk_t FBM[64]; static int has_fb[64];   // optional int16 MLP per layer, used only when the uint8 MLP clips
static int n_fb, n_mlp, fb_min = 1;   // KFB_MIN: clipped+saturated values needed to trigger the int16 rerun
static double t_npu, t_host, t_lm;
static float MNEG = -30.f;   // masked score; KMASKCLIP=1 -> -1e9, clipped to each NB's calibrated mask minimum (per-layer mask value)

static double now(void) { struct timeval tv; gettimeofday(&tv, NULL); return tv.tv_sec + tv.tv_usec * 1e-6; }

static void *read_all(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "open %s failed\n", p); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(*n); if (fread(b, 1, *n, f) != *n) { fprintf(stderr, "read %s failed\n", p); exit(1); }
    fclose(f); return b;
}

static int esz(const vip_buffer_create_params_t *p) { return p->data_format == VIP_BUFFER_FORMAT_INT16 ? 2 : 1; }

static volatile sig_atomic_t g_stop = 0;
static void on_stop(int sig) { (void)sig; g_stop = 1; }
static inline int qround(float q) { return (int)lrintf(q < -1e6f ? -1e6f : q > 1e6f ? 1e6f : q); }   // clamp before int: -1e9 mask / small scale overflowed int32 (sign wrap)
// quantize n floats into a buffer region (element offset off)
// returns how many values fell outside the representable range (clipped)
static int qstore(const vip_buffer_create_params_t *p, void *base, size_t off, const float *x, size_t n) {
    int c = 0;
    if (p->data_format == VIP_BUFFER_FORMAT_UINT8) {
        uint8_t *d = (uint8_t *)base + off; float s = p->quant_data.affine.scale; int zp = p->quant_data.affine.zeroPoint;
        for (size_t i = 0; i < n; i++) { int v = qround(x[i] / s) + zp; c += v < 0 || v > 255; d[i] = v < 0 ? 0 : v > 255 ? 255 : v; }
    } else if (p->data_format == VIP_BUFFER_FORMAT_INT8) {
        int8_t *d = (int8_t *)base + off; float s = p->quant_data.affine.scale; int zp = p->quant_data.affine.zeroPoint;
        for (size_t i = 0; i < n; i++) { int v = qround(x[i] / s) + zp; c += v < -128 || v > 127; d[i] = v < -128 ? -128 : v > 127 ? 127 : v; }
    } else {
        int16_t *d = (int16_t *)base + off; float m = ldexpf(1.f, p->quant_data.dfp.fixed_point_pos);
        for (size_t i = 0; i < n; i++) { int v = qround(x[i] * m); c += v < -32768 || v > 32767; d[i] = v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
    }
    return c;
}

// number of saturated codes in a uint8 output buffer (0 or 255); 0 for other formats
static int nsat(const vip_buffer_create_params_t *p, const void *base, size_t n) {
    if (p->data_format != VIP_BUFFER_FORMAT_UINT8) return 0;
    const uint8_t *s = base; int c = 0;
    for (size_t i = 0; i < n; i++) c += s[i] == 0 || s[i] == 255;
    return c;
}

static void qfill(const vip_buffer_create_params_t *p, void *base, size_t off, float val, size_t n) {
    float tmp[256]; for (int i = 0; i < 256; i++) tmp[i] = val;
    while (n) { size_t k = n > 256 ? 256 : n; qstore(p, base, off, tmp, k); off += k; n -= k; }
}

static void dqload(const vip_buffer_create_params_t *p, const void *base, float *y, size_t n) {
    if (p->data_format == VIP_BUFFER_FORMAT_UINT8) {
        const uint8_t *s = base; float sc = p->quant_data.affine.scale; int zp = p->quant_data.affine.zeroPoint;
        for (size_t i = 0; i < n; i++) y[i] = (s[i] - zp) * sc;
    } else if (p->data_format == VIP_BUFFER_FORMAT_INT8) {
        const int8_t *s = base; float sc = p->quant_data.affine.scale; int zp = p->quant_data.affine.zeroPoint;
        for (size_t i = 0; i < n; i++) y[i] = (s[i] - zp) * sc;
    } else {
        const int16_t *s = base; float m = ldexpf(1.f, -p->quant_data.dfp.fixed_point_pos);
        for (size_t i = 0; i < n; i++) y[i] = s[i] * m;
    }
}

static void query(vip_network net, int is_in, int i, vip_buffer_create_params_t *p) {
    memset(p, 0, sizeof(*p));
    p->memory_type = VIP_BUFFER_MEMORY_TYPE_DEFAULT;
#define Q(prop, dst) (is_in ? vip_query_input(net, i, prop, dst) : vip_query_output(net, i, prop, dst))
    Q(VIP_BUFFER_PROP_DATA_FORMAT, &p->data_format);
    Q(VIP_BUFFER_PROP_NUM_OF_DIMENSION, &p->num_of_dims);
    Q(VIP_BUFFER_PROP_SIZES_OF_DIMENSION, p->sizes);
    Q(VIP_BUFFER_PROP_QUANT_FORMAT, &p->quant_format);
    {   // quant_data is a union: dfp.fixed_point_pos aliases affine.scale -> query into locals
        vip_int32_t fl = 0, zp = 0; vip_float_t sc = 0;
        Q(VIP_BUFFER_PROP_FIXED_POINT_POS, &fl);
        Q(VIP_BUFFER_PROP_TF_SCALE, &sc);
        Q(VIP_BUFFER_PROP_TF_ZERO_POINT, &zp);
        memset(&p->quant_data, 0, sizeof(p->quant_data));
        if (p->quant_format == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT) p->quant_data.dfp.fixed_point_pos = fl;
        else { p->quant_data.affine.scale = sc; p->quant_data.affine.zeroPoint = zp; }
    }
#undef Q
}

static void blk_load(blk_t *b, const char *path) {
#ifdef KORT
    ort_next_path = path; size_t n = 0; void *data = NULL;
#else
    size_t n; void *data = read_all(path, &n);
#endif
    if (vip_create_network(data, n, VIP_CREATE_NETWORK_FROM_MEMORY, &b->net) != VIP_SUCCESS) { fprintf(stderr, "create %s failed\n", path); exit(1); }
    free(data);
    uint32_t ni = 0, no = 0;
    vip_query_network(b->net, VIP_NETWORK_PROP_INPUT_COUNT, &ni);
    vip_query_network(b->net, VIP_NETWORK_PROP_OUTPUT_COUNT, &no);
    if ((int)ni != b->nin || (int)no != b->nout) { fprintf(stderr, "%s io count %u/%u vs cfg %d/%d\n", b->name, ni, no, b->nin, b->nout); exit(1); }
    for (int i = 0; i < b->nin; i++) {
        query(b->net, 1, i, &b->ip[i]);
        if (vip_create_buffer(&b->ip[i], sizeof(b->ip[i]), &b->in[i]) != VIP_SUCCESS) { fprintf(stderr, "%s in buf %d\n", b->name, i); exit(1); }
        b->inbytes[i] = vip_get_buffer_size(b->in[i]);
    }
    for (int i = 0; i < b->nout; i++) {
        query(b->net, 0, i, &b->op[i]);
        if (vip_create_buffer(&b->op[i], sizeof(b->op[i]), &b->out[i]) != VIP_SUCCESS) { fprintf(stderr, "%s out buf %d\n", b->name, i); exit(1); }
        b->outbytes[i] = vip_get_buffer_size(b->out[i]);
    }
    if (vip_prepare_network(b->net) != VIP_SUCCESS) { fprintf(stderr, "prepare %s failed\n", b->name); exit(1); }
    for (int i = 0; i < b->nin; i++) { vip_set_input(b->net, i, b->in[i]); b->inp[i] = vip_map_buffer(b->in[i]); }
    for (int i = 0; i < b->nout; i++) { vip_set_output(b->net, i, b->out[i]); b->outp[i] = vip_map_buffer(b->out[i]); }
}

static int in_idx(blk_t *b, int role) { for (int i = 0; i < b->nin; i++) if (b->inrole[i] == role) return i; fprintf(stderr, "%s no in role %d\n", b->name, role); exit(1); }
static int out_idx(blk_t *b, int role) { for (int i = 0; i < b->nout; i++) if (b->outrole[i] == role) return i; fprintf(stderr, "%s no out role %d\n", b->name, role); exit(1); }

static void blk_run(blk_t *b) {
    double t0 = now();
    for (int i = 0; i < b->nin; i++) vip_flush_buffer(b->in[i], VIP_BUFFER_OPER_TYPE_FLUSH);
    if (vip_run_network(b->net) != VIP_SUCCESS) { fprintf(stderr, "run %s failed\n", b->name); exit(1); }
    for (int i = 0; i < b->nout; i++) vip_flush_buffer(b->out[i], VIP_BUFFER_OPER_TYPE_INVALIDATE);
    t_npu += now() - t0;
}

static void rms(const float *x, const float *w, float *y) {
    double s = 0; for (int i = 0; i < D; i++) s += (double)x[i] * x[i];
    float r = 1.f / sqrtf((float)(s / D) + EPS);
    for (int i = 0; i < D; i++) y[i] = w[i] * (x[i] * r);
}

// ---- lm_head: int8 shortlist (NEON sdot) + exact fp16 rescore of top-K ----
#define NT 8
#define TOPK 8
static int8_t *embq; static float *embs;   // per-row int8 copy of the tied embedding
static int use_q8 = 1;
typedef struct { const float *h; const int8_t *hq; float hs; int lo, hi; int idx[TOPK]; float val[TOPK]; } lmjob_t;
static void topk_push(lmjob_t *j, int v, float x) {
    if (x <= j->val[TOPK - 1]) return;
    int k = TOPK - 1; while (k > 0 && j->val[k - 1] < x) { j->val[k] = j->val[k - 1]; j->idx[k] = j->idx[k - 1]; k--; }
    j->val[k] = x; j->idx[k] = v;
}
static float dot16(const f16_t *e, const float *h) { float acc = 0; for (int i = 0; i < D; i++) acc += (float)e[i] * h[i]; return acc; }
static void *lm_worker(void *a) {
    lmjob_t *j = a;
    for (int k = 0; k < TOPK; k++) { j->val[k] = -INFINITY; j->idx[k] = -1; }
    for (int v = j->lo; v < j->hi; v++) {
        float x;
        if (use_q8) {
            const int8_t *e = embq + (size_t)v * D;
#if defined(__aarch64__)
            int32x4_t acc = vdupq_n_s32(0);
            for (int i = 0; i < D; i += 16) acc = vdotq_s32(acc, vld1q_s8(e + i), vld1q_s8(j->hq + i));
            x = vaddvq_s32(acc) * embs[v];
#else
            int32_t acc = 0; for (int i = 0; i < D; i++) acc += e[i] * j->hq[i];
            x = acc * embs[v];
#endif
        } else x = dot16(emb + (size_t)v * D, j->h);
        topk_push(j, v, x);
    }
    return NULL;
}
static void quantize_emb(void) {
    embq = malloc((size_t)V * D); embs = malloc((size_t)V * sizeof(float));
    for (int v = 0; v < V; v++) {
        const f16_t *e = emb + (size_t)v * D; float m = 1e-12f;
        for (int i = 0; i < D; i++) { float a = fabsf((float)e[i]); if (a > m) m = a; }
        float s = m / 127.f; embs[v] = s;
        for (int i = 0; i < D; i++) embq[(size_t)v * D + i] = (int8_t)lrintf((float)e[i] / s);
    }
}
static int lm_argmax(const float *x) {
    double t0 = now();
    float h[4096]; int8_t hq[4096]; rms(x, normw, h);
    float m = 1e-12f; for (int i = 0; i < D; i++) if (fabsf(h[i]) > m) m = fabsf(h[i]);
    float hs = m / 127.f; for (int i = 0; i < D; i++) hq[i] = (int8_t)lrintf(h[i] / hs);
    pthread_t th[NT]; lmjob_t jb[NT];
    for (int t = 0; t < NT; t++) { jb[t].h = h; jb[t].hq = hq; jb[t].hs = hs; jb[t].lo = (int)((long)V * t / NT); jb[t].hi = (int)((long)V * (t + 1) / NT); pthread_create(&th[t], NULL, lm_worker, &jb[t]); }
    int best = -1; float bv = -INFINITY;
    for (int t = 0; t < NT; t++) {
        pthread_join(th[t], NULL);
        for (int k = 0; k < TOPK; k++) {
            int v = jb[t].idx[k]; if (v < 0) continue;
            float e = use_q8 ? dot16(emb + (size_t)v * D, h) : jb[t].val[k];   // exact rescore
            if (e > bv) { bv = e; best = v; }
        }
    }
    t_lm += now() - t0; return best;
}

// reset per-prompt KV / mask state in every ATT block
static void reset_state(void) {
    for (int L = 0; L < NL; L++) {
        blk_t *a = &B[2 * L];
        int ik = in_idx(a, R_PK), iv = in_idx(a, R_PV), im = in_idx(a, R_MASK);
        size_t slot = HD, row = (size_t)(CTX - TT) * HD;
        for (int h = 0; h < NKV; h++) {
            qfill(&a->ip[ik], a->inp[ik], h * row, 0.f, row);
            qfill(&a->ip[iv], a->inp[iv], h * row, 0.f, row);
            for (int s = 0; s < PFX; s++) {
                qstore(&a->ip[ik], a->inp[ik], h * row + s * slot, pfxK + (((size_t)L * NKV + h) * PFX + s) * HD, HD);
                qstore(&a->ip[iv], a->inp[iv], h * row + s * slot, pfxV + (((size_t)L * NKV + h) * PFX + s) * HD, HD);
            }
        }
        if (TT > 1) continue;   // T-token NBs: mask rebuilt per call in stepT
        qfill(&a->ip[im], a->inp[im], 0, -30.f, CTX);
        qfill(&a->ip[im], a->inp[im], 0, 0.f, PFX);
        qfill(&a->ip[im], a->inp[im], CTX - 1, 0.f, 1);
    }
}

// one token at position t through 32 layers; x in/out (residual, fp32)
static void step(int tok, int t, float *x) {
    float h[4096], o[4096], kv[1024];
    double th0 = now(), npu0 = t_npu;
    for (int i = 0; i < D; i++) x[i] = (float)emb[(size_t)tok * D + i];
    for (int L = 0; L < NL; L++) {
        blk_t *a = &B[2 * L], *m = &B[2 * L + 1];
        rms(x, win + (size_t)L * D, h);
        int ih = in_idx(a, R_H);
        qstore(&a->ip[ih], a->inp[ih], 0, h, D);
        qstore(&a->ip[in_idx(a, R_COS)], a->inp[in_idx(a, R_COS)], 0, rcos + ((size_t)L * CTX + t) * HALF, HALF);
        qstore(&a->ip[in_idx(a, R_SIN)], a->inp[in_idx(a, R_SIN)], 0, rsin + ((size_t)L * CTX + t) * HALF, HALF);
        blk_run(a);
        int oo = out_idx(a, O_MAIN);
        dqload(&a->op[oo], a->outp[oo], o, D);
        if (t < CTX - 1) {   // append k/v of this position into the past slots for later tokens
            int ik = in_idx(a, R_PK), iv = in_idx(a, R_PV), im = in_idx(a, R_MASK);
            size_t row = (size_t)(CTX - 1) * HD;
            int ok_ = out_idx(a, O_K), ov = out_idx(a, O_V);
            dqload(&a->op[ok_], a->outp[ok_], kv, NKV * HD);
            for (int hh = 0; hh < NKV; hh++) qstore(&a->ip[ik], a->inp[ik], hh * row + (size_t)t * HD, kv + hh * HD, HD);
            dqload(&a->op[ov], a->outp[ov], kv, NKV * HD);
            for (int hh = 0; hh < NKV; hh++) qstore(&a->ip[iv], a->inp[iv], hh * row + (size_t)t * HD, kv + hh * HD, HD);
            qfill(&a->ip[im], a->inp[im], t, 0.f, 1);   // visible from the next position on
        }
        for (int i = 0; i < D; i++) x[i] += o[i];
        rms(x, wpost + (size_t)L * D, h);
        int im2 = in_idx(m, R_H), om = out_idx(m, O_MAIN);
        int clip = qstore(&m->ip[im2], m->inp[im2], 0, h, D);
        blk_run(m); n_mlp++;
        if (has_fb[L] && clip + nsat(&m->op[om], m->outp[om], D) >= fb_min) {   // massive activation: redo this layer in int16
            m = &FBM[L]; im2 = in_idx(m, R_H); om = out_idx(m, O_MAIN);
            qstore(&m->ip[im2], m->inp[im2], 0, h, D);
            blk_run(m); n_fb++;
        }
        dqload(&m->op[om], m->outp[om], o, D);
        for (int i = 0; i < D; i++) x[i] += o[i];
    }
    t_host += (now() - th0) - (t_npu - npu0);
}

// n (<= TT) tokens at positions t0..t0+n-1 through 32 layers in ONE call per block (T-token NBs).
// X: n rows of residual (fp32), in/out. Past k/v slots: absolute positions < CTX-TT; the NB's last TT mask
// columns are the current rows (causal). Rows >= n are padding (zero input, outputs ignored).
// Slots >= t0 written by an earlier, rejected draft are hidden by the mask and overwritten later.
static float *bufO, *bufK;
// --- 이미지 입력(VLM) ---
// 프롬프트 안의 이미지 토큰(IMG_TOK) 자리에 바깥에서 준 임베딩 행을 넣고, RoPE는 mRoPE(t/h/w 3축) 위치로 조합한다.
// 주파수 j: j%3==1 && j<3*sec1 → h축, j%3==2 && j<3*sec2 → w축, 나머지 t축 (mrope_section [24,20,20], 인터리브).
// 축별 위치 p로 cos[j] = rcos[L][p][j] (1D 표 재사용). 프롬프트 뒤(생성) 슬롯은 위치 = 슬롯 + delta.
#define IMG_TOK 128020
static const int MSEC[3] = {24, 20, 20};
static const float *imgE; static int *imgRow;   // imgRow[slot] = 이미지 행 번호 (-1 = 일반 토큰)
static const int32_t *posP; static int posN, posDelta;   // posP[axis*posN + slot]
static inline int posOf(int axis, int slot) { return slot < posN ? posP[axis * posN + slot] : slot + posDelta; }
static void rope_row(int L, int slot, float *c, float *s) {
    if (!posP) { memcpy(c, rcos + ((size_t)L * CTX + slot) * HALF, HALF * 4); memcpy(s, rsin + ((size_t)L * CTX + slot) * HALF, HALF * 4); return; }
    int p0 = posOf(0, slot), p1 = posOf(1, slot), p2 = posOf(2, slot);
    for (int j = 0; j < HALF; j++) {
        int p = (j % 3 == 1 && j < 3 * MSEC[1]) ? p1 : (j % 3 == 2 && j < 3 * MSEC[2]) ? p2 : p0;
        c[j] = rcos[((size_t)L * CTX + p) * HALF + j]; s[j] = rsin[((size_t)L * CTX + p) * HALF + j];
    }
}
static void stepT(const int *toks, int t0, int n, float *X, int embed) {
    float h[4096];
    double th0 = now(), npu0 = t_npu;
    int Lp = CTX - TT; size_t row = (size_t)Lp * HD;
    if (embed) for (int r = 0; r < n; r++) {
        int ir = (imgE && imgRow) ? imgRow[t0 + r] : -1;
        if (ir >= 0) memcpy(X + (size_t)r * D, imgE + (size_t)ir * D, D * 4);
        else for (int i = 0; i < D; i++) X[(size_t)r * D + i] = (float)emb[(size_t)toks[r] * D + i];
    }
    float rc_[256], rs_[256];
    for (int L = 0; L < NL; L++) {
        blk_t *a = &B[2 * L], *m = &B[2 * L + 1];
        int ih = in_idx(a, R_H), ic = in_idx(a, R_COS), is = in_idx(a, R_SIN), im = in_idx(a, R_MASK);
        for (int r = 0; r < TT; r++) {
            if (r < n) {
                rms(X + (size_t)r * D, win + (size_t)L * D, h);
                qstore(&a->ip[ih], a->inp[ih], (size_t)r * D, h, D);
                rope_row(L, t0 + r, rc_, rs_);
                qstore(&a->ip[ic], a->inp[ic], (size_t)r * HALF, rc_, HALF);
                qstore(&a->ip[is], a->inp[is], (size_t)r * HALF, rs_, HALF);
            } else {
                qfill(&a->ip[ih], a->inp[ih], (size_t)r * D, 0.f, D);
                qfill(&a->ip[ic], a->inp[ic], (size_t)r * HALF, 1.f, HALF);
                qfill(&a->ip[is], a->inp[is], (size_t)r * HALF, 0.f, HALF);
            }
            size_t mo = (size_t)r * CTX;
            qfill(&a->ip[im], a->inp[im], mo, MNEG, CTX);
            qfill(&a->ip[im], a->inp[im], mo, 0.f, t0);
            qfill(&a->ip[im], a->inp[im], mo + Lp, 0.f, (r < n ? r : n - 1) + 1);
        }
        blk_run(a);
        int oo = out_idx(a, O_MAIN), ok_ = out_idx(a, O_K), ov = out_idx(a, O_V);
        dqload(&a->op[oo], a->outp[oo], bufO, (size_t)TT * D);
        int ik = in_idx(a, R_PK), iv = in_idx(a, R_PV);
        dqload(&a->op[ok_], a->outp[ok_], bufK, (size_t)NKV * TT * HD);
        for (int hh = 0; hh < NKV; hh++) for (int r = 0; r < n && t0 + r < Lp; r++)
            qstore(&a->ip[ik], a->inp[ik], hh * row + (size_t)(t0 + r) * HD, bufK + ((size_t)hh * TT + r) * HD, HD);
        dqload(&a->op[ov], a->outp[ov], bufK, (size_t)NKV * TT * HD);
        for (int hh = 0; hh < NKV; hh++) for (int r = 0; r < n && t0 + r < Lp; r++)
            qstore(&a->ip[iv], a->inp[iv], hh * row + (size_t)(t0 + r) * HD, bufK + ((size_t)hh * TT + r) * HD, HD);
        for (int r = 0; r < n; r++) for (int i = 0; i < D; i++) X[(size_t)r * D + i] += bufO[(size_t)r * D + i];
        int im2 = in_idx(m, R_H), om = out_idx(m, O_MAIN);
        for (int r = 0; r < TT; r++) {
            if (r < n) { rms(X + (size_t)r * D, wpost + (size_t)L * D, h); qstore(&m->ip[im2], m->inp[im2], (size_t)r * D, h, D); }
            else qfill(&m->ip[im2], m->inp[im2], (size_t)r * D, 0.f, D);
        }
        blk_run(m); n_mlp++;
        dqload(&m->op[om], m->outp[om], bufO, (size_t)TT * D);
        for (int r = 0; r < n; r++) for (int i = 0; i < D; i++) X[(size_t)r * D + i] += bufO[(size_t)r * D + i];
    }
    t_host += (now() - th0) - (t_npu - npu0);
}

// prompt-lookup draft: find the most recent earlier occurrence of the last 2 (else 1) tokens of seq[0..len)
// and propose the tokens that followed it. returns number of draft tokens (<= maxd).
static int32_t *dcorp; static int dclen;   // optional <dir>/draft.bin: int32 n + token ids of typical replies (not test data)
static int draft_in(const int32_t *c, int clen, const int *seq, int len, int *d, int maxd, int g) {
    for (int j = clen - 2; j >= g - 1; j--) {
        int ok = 1;
        for (int k = 0; k < g; k++) if (c[j - k] != seq[len - 1 - k]) { ok = 0; break; }
        if (!ok) continue;
        int nd = 0;
        for (int k = j + 1; k < clen && nd < maxd; k++) d[nd++] = c[k];
        if (nd) return nd;
    }
    return 0;
}
static int draft(const int *seq, int len, int *d, int maxd) {
    int nd;
    if ((nd = draft_in((const int32_t *)seq, len - 1, seq, len, d, maxd, 2))) return nd;            // echo of prompt / own reply
    if (dcorp && len >= 3 && (nd = draft_in(dcorp, dclen, seq, len, d, maxd, 3))) return nd;      // typical reply phrasing
    if (dcorp && (nd = draft_in(dcorp, dclen, seq, len, d, maxd, 2))) return nd;
    return draft_in((const int32_t *)seq, len - 1, seq, len, d, maxd, 1);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 4) { fprintf(stderr, "usage: %s dir prompts.bin out.txt [start] [max_new]\n", argv[0]); return 1; }
    const char *dir = argv[1]; int start = argc > 4 ? atoi(argv[4]) : 0, max_new = argc > 5 ? atoi(argv[5]) : 96;
    char p[512];
    if (getenv("KVIS")) {   // 이미지 인코더 NB 단독: KVIS=<nb> runner x <in.f32> <out.f32> [반복] → float 입력을 양자화해 돌리고 float 출력 저장
        if (vip_init() != VIP_SUCCESS) { fprintf(stderr, "vip_init failed\n"); return 1; }
        static blk_t v; strcpy(v.name, "vis"); v.nin = 1; v.nout = 1;
        double tl = now(); blk_load(&v, getenv("KVIS")); printf("vis load %.2fs in %u out %u bytes\n", now() - tl, (unsigned)v.inbytes[0], (unsigned)v.outbytes[0]);
        size_t ni_, no_ = 1; float *xin = read_all(argv[2], &ni_); ni_ /= 4;
        for (unsigned k = 0; k < v.op[0].num_of_dims; k++) no_ *= v.op[0].sizes[k];
        float *yo = malloc(no_ * 4); int reps = argc > 4 ? atoi(argv[4]) : 3;
        for (int r = 0; r < reps; r++) {
            double t0 = now(); int sat = qstore(&v.ip[0], v.inp[0], 0, xin, ni_); double t1 = now();
            blk_run(&v); double t2 = now(); dqload(&v.op[0], v.outp[0], yo, no_);
            printf("vis run %d: quant %.1fms npu %.1fms deq %.1fms (in sat %d, n_in %zu n_out %zu)\n", r, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (now() - t2) * 1e3, sat, ni_, no_);
        }
        FILE *fo = fopen(argv[3], "wb"); fwrite(yo, 4, no_, fo); fclose(fo); return 0;
    }
    snprintf(p, sizeof p, "%s/host.bin", dir);
    size_t hn; int32_t *hd = read_all(p, &hn);
    V = hd[1]; D = hd[2]; NL = hd[3]; CTX = hd[4]; PFX = hd[5]; HD = hd[6]; NKV = hd[7]; memcpy(&EPS, &hd[8], 4); HALF = HD / 2;
    if (hd[9]) for (int i = 0; i < 4; i++) EOS[i] = hd[9 + i] ? hd[9 + i] : -1;
    float *f = (float *)(hd + 16);
    normw = f; f += D; win = f; f += (size_t)NL * D; wpost = f; f += (size_t)NL * D;
    rcos = f; f += (size_t)NL * CTX * HALF; rsin = f; f += (size_t)NL * CTX * HALF;
    pfxK = f; f += (size_t)NL * NKV * PFX * HD; pfxV = f; f += (size_t)NL * NKV * PFX * HD;
    emb = (f16_t *)f;
    if ((char *)(emb + (size_t)V * D) != (char *)hd + hn) { fprintf(stderr, "host.bin size mismatch\n"); return 1; }
    printf("host: V=%d D=%d NL=%d CTX=%d PFX=%d eps=%g\n", V, D, NL, CTX, PFX, EPS);

    double tq = now(); quantize_emb(); printf("emb int8 quantized in %.1fs\n", now() - tq);
    if (getenv("KLMBENCH")) {   // CPU-only: compare fp16 full scan vs int8 shortlist on random-ish hiddens
        float xx[4096]; int agree = 0, N = 40; double a16 = 0, a8 = 0;
        for (int r = 0; r < N; r++) {
            for (int i = 0; i < D; i++) xx[i] = (float)emb[(size_t)(1000 + 977 * r) * D + i] * 3.f + 0.01f * ((i * 7919 + r) % 101 - 50);
            use_q8 = 0; t_lm = 0; int b16 = lm_argmax(xx); a16 += t_lm;
            use_q8 = 1; t_lm = 0; int b8 = lm_argmax(xx); a8 += t_lm;
            agree += (b16 == b8);
        }
        printf("lm fp16 %.1fms  int8+rescore %.1fms  agree %d/%d\n", a16 / N * 1e3, a8 / N * 1e3, agree, N);
        return 0;
    }
    if (vip_init() != VIP_SUCCESS) { fprintf(stderr, "vip_init failed\n"); return 1; }
    snprintf(p, sizeof p, "%s/blocks.txt", dir);
    FILE *bf = fopen(p, "r"); if (!bf) { fprintf(stderr, "no blocks.txt\n"); return 1; }
    double tl = now();
    for (int i = 0; i < 2 * NL; i++) {
        blk_t *b = &B[i]; char path[256];
        if (fscanf(bf, "%31s %255s %d", b->name, path, &b->nin) != 3) { fprintf(stderr, "blocks.txt line %d\n", i); return 1; }
        for (int k = 0; k < b->nin; k++) fscanf(bf, "%d", &b->inrole[k]);
        fscanf(bf, "%d", &b->nout);
        for (int k = 0; k < b->nout; k++) fscanf(bf, "%d", &b->outrole[k]);
        char full[512]; snprintf(full, sizeof full, "%s/%s", dir, path);
        blk_load(b, full);
    }
    if (getenv("KMASKCLIP")) MNEG = -1e9f;
    if (getenv("KFB_MIN")) fb_min = atoi(getenv("KFB_MIN"));
    int nfbl = 0;   // optional extra lines: "LxxM_fb path 1 0 1 0" -> int16 fallback MLP for layer xx
    while (1) {
        blk_t b; char path[256], full[512];
        memset(&b, 0, sizeof b);
        if (fscanf(bf, "%31s %255s %d", b.name, path, &b.nin) != 3) break;
        for (int k = 0; k < b.nin; k++) fscanf(bf, "%d", &b.inrole[k]);
        fscanf(bf, "%d", &b.nout);
        for (int k = 0; k < b.nout; k++) fscanf(bf, "%d", &b.outrole[k]);
        int L = atoi(b.name + 1);
        if (L < 0 || L >= NL || !strstr(b.name, "_fb")) { fprintf(stderr, "bad fallback line %s\n", b.name); return 1; }
        snprintf(full, sizeof full, "%s/%s", dir, path);
        if (getenv("KVERBOSE")) fprintf(stderr, "fallback %s -> %s\n", b.name, full);
        FBM[L] = b; blk_load(&FBM[L], full); has_fb[L] = 1; nfbl++;
    }
    fclose(bf);
    { int ih = in_idx(&B[0], R_H); TT = B[0].inbytes[ih] / esz(&B[0].ip[ih]) / D; }
    snprintf(p, sizeof p, "%s/draft.bin", dir);
    if (TT > 1 && !getenv("KNOCORP")) { FILE *df = fopen(p, "rb"); if (df) { fclose(df); size_t dn; int32_t *dd = read_all(p, &dn); dclen = dd[0]; dcorp = dd + 1; printf("draft corpus %d tokens\n", dclen); } }
    bufO = malloc(sizeof(float) * TT * 4096); bufK = malloc(sizeof(float) * TT * 4096);
    printf("loaded %d NBs (+%d fallback) in %.1fs, T=%d rows per call\n", 2 * NL, nfbl, now() - tl, TT); fflush(stdout);
    if (getenv("KDEBUG")) {
        int ids_[] = {0, 1, 6, 18};
        for (int z = 0; z < 4; z++) { blk_t *b = &B[ids_[z]];
            for (int i = 0; i < b->nin; i++) printf("%s in%d role%d fmt%d q%d scale%g zp%d fl%d dims%u [%u %u %u %u] bytes%u\n", b->name, i, b->inrole[i], b->ip[i].data_format, b->ip[i].quant_format, b->ip[i].quant_data.affine.scale, b->ip[i].quant_data.affine.zeroPoint, b->ip[i].quant_data.dfp.fixed_point_pos, b->ip[i].num_of_dims, b->ip[i].sizes[0], b->ip[i].sizes[1], b->ip[i].sizes[2], b->ip[i].sizes[3], b->inbytes[i]);
            for (int i = 0; i < b->nout; i++) printf("%s out%d role%d fmt%d q%d scale%g zp%d fl%d bytes%u\n", b->name, i, b->outrole[i], b->op[i].data_format, b->op[i].quant_format, b->op[i].quant_data.affine.scale, b->op[i].quant_data.affine.zeroPoint, b->op[i].quant_data.dfp.fixed_point_pos, b->outbytes[i]); }
        return 0;
    }

    size_t pn; int32_t *pr = read_all(argv[2], &pn);
    int np = pr[0]; int32_t *q = pr + 1;
    FILE *out = fopen(argv[3], start ? "a" : "w");
    float x[4096]; float *XT = malloc(sizeof(float) * 16 * 4096);
    if (getenv("KTF")) {   // teacher forcing: file = count, {ntot, nprompt, ids[ntot]}; out line = idx nprompt board_argmax...
        int tot = 0, hit = 0;
        for (int pi = 0; pi < np; pi++) {
            int n = q[0], n0 = q[1]; int32_t *ids = q + 2; q += 2 + n;
            if (pi < start) continue;
            double t0 = now(); t_npu = t_host = t_lm = 0; n_fb = n_mlp = 0;
            reset_state();
            fprintf(out, "%d %d", pi, n0);
            int h1 = 0;
            if (TT > 1) {
                for (int t = PFX; t < n - 1 && t + TT <= CTX - TT; t += TT) {
                    int k = n - 1 - t < TT ? n - 1 - t : TT;
                    stepT(ids + t, t, k, XT, 1);
                    for (int r = 0; r < k; r++) if (t + r >= n0 - 1) { int a = lm_argmax(XT + (size_t)r * D); fprintf(out, " %d", a); h1 += a == ids[t + r + 1]; }
                }
            } else
            for (int t = PFX; t < n - 1 && t < CTX; t++) {
                step(ids[t], t, x);
                if (t >= n0 - 1) { int a = lm_argmax(x); fprintf(out, " %d", a); h1 += a == ids[t + 1]; }
            }
            fprintf(out, "\n"); fflush(out);
            tot += n - n0; hit += h1;
            printf("[%d/%d] tf %d/%d  cum %.3f  %.1fs fallback %d/%d\n", pi + 1, np, h1, n - n0, (double)hit / tot, now() - t0, n_fb, n_mlp);
        }
        fclose(out); return 0;
    }
    if (getenv("KVQ") && TT > 1) {   // 이미지+질문 묶음 검증: vq.bin (make_img_inputs.py) → out 줄 "qi id..." + 시간
        size_t vn; int32_t *vb = read_all(getenv("KVQ"), &vn); int nq = vb[0]; int32_t *vp = vb + 1;
        static int rowmap[4096]; static int prevIds[4096]; int prevN = 0; const float *prevE = NULL; int prevNi = 0;
        int reuse = getenv("KREUSE") != NULL;   // 같은 사진·같은 앞부분이면 이전 프롬프트의 K/V 를 그대로 쓰고 달라진 곳부터 계산
        for (int qi = 0; qi < nq; qi++) {
            int n = vp[0], ni = vp[1], dd = vp[2]; int32_t *ids = vp + 3; posP = ids + n; posN = n; imgE = (float *)(posP + 3 * n); vp = (int32_t *)(imgE + (size_t)ni * dd);
            if (dd != D || n + 2 * TT >= CTX) { printf("[%d] skip n=%d D=%d\n", qi, n, dd); continue; }
            int pm = 0; for (int a = 0; a < 3; a++) for (int i = 0; i < n; i++) if (posP[a * n + i] > pm) pm = posP[a * n + i];
            posDelta = pm + 1 - n;
            for (int i = 0, k = 0; i < n; i++) rowmap[i] = ids[i] == IMG_TOK ? k++ : -1;
            imgRow = rowmap;
            int c = 0;   // 재사용 가능한 앞부분 길이 (이전 프롬프트 범위 안, 생성 토큰이 덮은 슬롯 제외)
            if (reuse && prevE && prevNi == ni && !memcmp(prevE, imgE, (size_t)ni * D * 4))
                while (c < n && c < prevN && ids[c] == prevIds[c]) c++;
            if (c >= n) c = n - 1;   // 마지막 토큰은 다시 계산해야 첫 답 토큰이 나옴
            double t0 = now(); t_npu = t_host = t_lm = 0;
            if (c <= PFX) { reset_state(); c = PFX; }
            static int seq[4096]; int len = 0, passes = 0, acc_all = 0, ngen = 0, tok = -1, t, d[16];
            for (int i = 0; i < n; i++) seq[len++] = ids[i];
            memcpy(prevIds, ids, n * sizeof(int)); prevN = n; prevE = imgE; prevNi = ni;
            // 앞 PFX 토큰은 host.bin 의 PC 계산 K/V 사용 (0번 토큰은 NPU uint8 에서 값이 튐, M5 attention sink) → 프롬프트는 반드시 같은 PFX(<|im_start|>user\n)로 시작해야 함
            for (t = c; t < n; t += TT) { int k = n - t < TT ? n - t : TT; stepT(ids + t, t, k, XT, 1); passes++; if (t + k >= n) tok = lm_argmax(XT + (size_t)(k - 1) * D); }
            if (c > PFX) printf("[%d] reuse %d/%d prompt tokens\n", qi + 1, c, n);
            imgRow = NULL;   // 생성 토큰은 일반 임베딩
            t = n; double tp = now() - t0;
            fprintf(out, "%d", qi);
            while (1) {
                fprintf(out, " %d", tok); ngen++; seq[len++] = tok;
                if (is_eos(tok) || ngen >= max_new || t + TT >= CTX - TT) break;
                int row[16]; row[0] = tok; int nd = getenv("KNOSPEC") ? 0 : draft(seq, len, d, TT - 1);
                for (int k = 0; k < nd; k++) row[1 + k] = d[k];
                stepT(row, t, 1 + nd, XT, 1); passes++;
                int acc = 0, stop = 0;
                for (int r = 0; r <= nd; r++) {
                    int a = lm_argmax(XT + (size_t)r * D);
                    if (r < nd && a == d[r]) { acc++; fprintf(out, " %d", a); ngen++; seq[len++] = a; if (is_eos(a) || ngen >= max_new) { stop = 1; break; } }
                    else { tok = a; break; }
                }
                acc_all += acc; t += 1 + acc;
                if (stop) break;
            }
            fprintf(out, "\n"); fflush(out);
            double dt = now() - t0;
            printf("[%d/%d] prompt %d (img %d) ttft %.2fs gen %d tok %.2fs (%.2f TPS) total %.2fs passes %d acc %d\n", qi + 1, nq, n, ni, tp, ngen, dt - tp, (ngen - 1) / (dt - tp + 1e-9), dt, passes, acc_all);
            fflush(stdout);
        }
        posP = NULL; imgE = NULL;
        fclose(out); return 0;
    }
    if (getenv("KCHAT") && TT > 1) {   // 대화 모드(앱용): stdin 한 줄 = 프롬프트 토큰 id들(PFX 접두 포함) → stdout "T id" 스트리밍, 끝에 "E ngen sec passes accepted n"
        static char lb[65536]; static int cids[4096];
        signal(SIGUSR1, on_stop);   // 앱이 SIGUSR1 → 지금 토큰까지만 내고 "E" (모델은 그대로 유지)
        { sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGUSR1); sigprocmask(SIG_UNBLOCK, &ss, NULL); }   // 안드로이드 앱(ART)이 막아 둔 SIGUSR1 이 자식에게 상속됨 → 풀어 줌
        printf("READY V=%d CTX=%d PFX=%d T=%d PID=%d\n", V, CTX, PFX, TT, (int)getpid()); fflush(stdout);
        while (fgets(lb, sizeof lb, stdin)) {
            g_stop = 0;
            int n = 0; char *pp = lb, *e;
            for (long v = strtol(pp, &e, 10); e != pp && n < 4096; v = strtol(pp, &e, 10)) { cids[n++] = (int)v; pp = e; }
            if (n <= PFX) { printf("X empty\n"); fflush(stdout); continue; }
            if (n + 2 * TT >= CTX) { printf("X toolong %d %d\n", n, CTX); fflush(stdout); continue; }
            double t0 = now(); t_npu = t_host = t_lm = 0; reset_state();
            static int seq[4096]; int len = 0, passes = 0, acc_all = 0, ngen = 0, tok = -1, t, d[16];
            for (int i = 0; i < n; i++) seq[len++] = cids[i];
            for (t = PFX; t < n; t += TT) { int k = n - t < TT ? n - t : TT; stepT(cids + t, t, k, XT, 1); passes++; if (t + k >= n) tok = lm_argmax(XT + (size_t)(k - 1) * D); }
            t = n; double tp = now() - t0;
            while (1) {
                printf("T %d\n", tok); fflush(stdout); ngen++; seq[len++] = tok;
                if (is_eos(tok) || ngen >= max_new || t + TT >= CTX - TT || g_stop) break;
                int row[16]; row[0] = tok; int nd = draft(seq, len, d, TT - 1);
                for (int k = 0; k < nd; k++) row[1 + k] = d[k];
                stepT(row, t, 1 + nd, XT, 1); passes++;
                int acc = 0, stop = 0;
                for (int r = 0; r <= nd; r++) {
                    int a = lm_argmax(XT + (size_t)r * D);
                    if (r < nd && a == d[r]) { acc++; printf("T %d\n", a); fflush(stdout); ngen++; seq[len++] = a; if (is_eos(a) || ngen >= max_new) { stop = 1; break; } }
                    else { tok = a; break; }
                }
                acc_all += acc; t += 1 + acc;
                if (stop) break;
            }
            printf("E %d %.3f %d %d %d %.3f\n", ngen, now() - t0, passes, acc_all, n, tp); fflush(stdout);
        }
        return 0;
    }
    for (int pi = 0; pi < np; pi++) {
        int n = q[0]; int32_t *ids = q + 1; q += 1 + n;
        if (pi < start) continue;
        double t0 = now(); t_npu = t_host = t_lm = 0; n_fb = n_mlp = 0;
        reset_state();
        int t, ngen = 0, tok = -1;
        if (TT > 1) {   // batched prompt + prompt-lookup speculative decode (greedy-exact w.r.t. the T-token NBs)
            static int seq[4096]; int len = 0, passes = 0, drafted = 0, accepted = 0, d[16];
            for (int i = 0; i < n; i++) seq[len++] = ids[i];
            for (t = PFX; t < n; t += TT) { int k = n - t < TT ? n - t : TT; stepT(ids + t, t, k, XT, 1); passes++; if (t + k >= n) tok = lm_argmax(XT + (size_t)(k - 1) * D); }
            t = n;   // positions fed so far
            double ttft = now() - t0;   // 첫 답 토큰이 나온 시점
            fprintf(out, "%d", pi);
            int nospec = getenv("KNOSPEC") != NULL;
            while (1) {
                fprintf(out, " %d", tok); ngen++; seq[len++] = tok;
                if (is_eos(tok) || ngen >= max_new || t + TT >= CTX - TT) break;
                int row[16]; row[0] = tok;
                int nd = nospec ? 0 : draft(seq, len, d, TT - 1);
                for (int k = 0; k < nd; k++) row[1 + k] = d[k];
                stepT(row, t, 1 + nd, XT, 1); passes++; drafted += nd;
                int acc = 0, stop = 0;
                for (int r = 0; r <= nd; r++) {
                    int a = lm_argmax(XT + (size_t)r * D);
                    if (r < nd && a == d[r]) {   // draft r confirmed: emit it and keep verifying
                        acc++; fprintf(out, " %d", a); ngen++; seq[len++] = a;
                        if (is_eos(a) || ngen >= max_new) { stop = 1; break; }
                    } else { tok = a; break; }
                }
                accepted += acc; t += 1 + acc;
                if (stop) break;
            }
            fprintf(out, "\n"); fflush(out);
            double dt = now() - t0;
            printf("[%d/%d] ttft %.2fs gen_tps %.2f | ", pi + 1, np, ttft, ngen > 1 ? (ngen - 1) / (dt - ttft) : 0);
            printf("[%d/%d] prompt %d tok, gen %d tok, %.1fs | passes %d (draft %d, accepted %d) | npu %.0fms/pass host %.0fms/pass lm %.0fms/tok\n",
                   pi + 1, np, n, ngen, dt, passes, drafted, accepted, t_npu / passes * 1e3, t_host / passes * 1e3, t_lm / ngen * 1e3);
            fflush(stdout);
            continue;
        }
        for (t = PFX; t < n; t++) step(ids[t], t, x);
        fprintf(out, "%d", pi);
        tok = lm_argmax(x);
        while (1) {
            fprintf(out, " %d", tok); ngen++;
            if (is_eos(tok) || ngen >= max_new || t >= CTX) break;
            step(tok, t, x); t++;
            tok = lm_argmax(x);
        }
        fprintf(out, "\n"); fflush(out);
        int nsteps = (n - PFX) + ngen - 1;
        double dt = now() - t0;
        printf("[%d/%d] prompt %d tok, gen %d tok, %.1fs | per step: npu %.0fms host %.0fms lm %.0fms | int16 fallback %d/%d MLP runs\n",
               pi + 1, np, n, ngen, dt, t_npu / nsteps * 1e3, t_host / nsteps * 1e3, t_lm / (ngen) * 1e3, n_fb, n_mlp);
        fflush(stdout);
    }
    fclose(out);
    return 0;
}
