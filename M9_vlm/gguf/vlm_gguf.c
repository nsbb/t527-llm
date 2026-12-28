// VLM 실행기 (llama.cpp, CPU): 이미지 임베딩(이미지 인코더 출력) + 질문 토큰을 Kanana GGUF(qwen3vl 구조)에 넣고 greedy 생성.
// 입력 vq.bin 은 NB 실행 때와 같은 파일 (scripts/make_img_inputs.py): 질문마다 [n, nimg, D] + ids[n] + pos[3][n] + emb[nimg*D]
// 이미지 토큰(128020) 자리에는 임베딩을, 나머지는 토큰 id를 넣고, 위치는 원본 모델의 mRoPE 위치(t, h, w)를 그대로 씀.
// VLM_EMB=<dir> 이면 vq.bin 임베딩 대신 <dir>/home<k>.f32 (기기에서 이미지 인코더가 만든 것) 사용
// usage: vlm_gguf <model.gguf> <vq.bin> <out.txt> <count> <max_new> <threads> [eos ids...]
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#define IMG_TOK 128020
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long kb(const char *key) { FILE *f = fopen("/proc/self/status", "r"); char l[256]; long v = -1; size_t k = strlen(key);
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, k)) { v = atol(l + k + 1); break; } fclose(f); return v; }
// 토큰 구간 [a,b) 처리. last=1 이면 마지막 위치 logits 출력
static int run_tokens(struct llama_context *ctx, struct llama_batch_ext *b, const int *ids, const int *pos, int n, int a, int e, int last) {
    llama_batch_ext_clear(b);
    for (int i = a; i < e; i++) {
        int k = llama_batch_ext_add_token(b, 0, ids[i]); if (k < 0) return -10;
        llama_pos p[4] = { pos[i], pos[n + i], pos[2 * n + i], 0 };
        llama_batch_ext_set_pos(b, k, p);
        if (last && i == e - 1) llama_batch_ext_set_output_logits(b, k, true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
}
static int run_embd(struct llama_context *ctx, struct llama_batch_ext *b, const float *emb, int D, const int *pos, int n, int a, int e, int last) {
    llama_batch_ext_clear(b);
    for (int i = a; i < e; i++) {
        struct llama_embd ed = { emb + (size_t)(i - a) * D, 1, (size_t)D };
        int k = llama_batch_ext_add_embd(b, 0, ed); if (k < 0) return -10;
        llama_pos p[4] = { pos[i], pos[n + i], pos[2 * n + i], 0 };
        llama_batch_ext_set_pos(b, k, p);
        if (last && i == e - 1) llama_batch_ext_set_output_logits(b, k, true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
}
int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 1; }
    int cnt = atoi(argv[4]), max_new = atoi(argv[5]), th = atoi(argv[6]); int eos[8], neos = 0;
    for (int i = 7; i < argc && neos < 8; i++) eos[neos++] = atoi(argv[i]);
    llama_backend_init();
    double tl = now();
    struct llama_model_params mp = llama_model_default_params(); mp.load_mode = getenv("CPU_MMAP") ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    struct llama_model *m = llama_model_load_from_file(argv[1], mp); if (!m) { fprintf(stderr, "load fail\n"); return 2; }
    struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = 512; cp.n_threads = th; cp.n_threads_batch = th;
    struct llama_context *ctx = llama_init_from_model(m, cp); if (!ctx) { fprintf(stderr, "ctx fail\n"); return 3; }
    struct llama_batch_ext *b = llama_batch_ext_init(ctx);
    const struct llama_vocab *vo = llama_model_get_vocab(m); int V = llama_vocab_n_tokens(vo);
    printf("load %.2fs threads %d RSS %ld MB\n", now() - tl, th, kb("VmRSS") / 1024);
    FILE *pf = fopen(argv[2], "rb"); int nq; fread(&nq, 4, 1, pf); FILE *out = fopen(argv[3], "w");
    double sttft = 0, stps = 0; int nd = 0;
    for (int qi = 0; qi < nq && qi < cnt; qi++) {
        int h[3]; fread(h, 4, 3, pf); int n = h[0], nimg = h[1], D = h[2];
        int *ids = (int *)malloc(4 * n), *pos = (int *)malloc(12 * n); float *emb = (float *)malloc(4 * (size_t)nimg * D);
        fread(ids, 4, n, pf); fread(pos, 4, 3 * n, pf); fread(emb, 4, (size_t)nimg * D, pf);
        if (getenv("VLM_EMB")) {   // 기기 이미지 인코더 출력으로 교체: <dir>/home<k>.f32 (질문 3개씩 사진 1장)
            char fn[512]; snprintf(fn, sizeof fn, "%s/home%d.f32", getenv("VLM_EMB"), qi / 3 + 1);
            FILE *ef = fopen(fn, "rb"); if (!ef || fread(emb, 4, (size_t)nimg * D, ef) != (size_t)nimg * D) { fprintf(stderr, "emb read fail %s\n", fn); return 6; } fclose(ef);
        }
        int a = 0; while (a < n && ids[a] != IMG_TOK) a++;
        int e = a; while (e < n && ids[e] == IMG_TOK) e++;
        if (e - a != nimg) { fprintf(stderr, "image token count %d != %d\n", e - a, nimg); return 5; }
        llama_memory_clear(llama_get_memory(ctx), 1);
        double t0 = now(); int r = 0;
        if (a > 0) r |= run_tokens(ctx, b, ids, pos, n, 0, a, 0);
        r |= run_embd(ctx, b, emb, D, pos, n, a, e, e == n);
        if (e < n) r |= run_tokens(ctx, b, ids, pos, n, e, n, 1);
        if (r) { fprintf(stderr, "process fail %d\n", r); return 4; }
        int p = 0; for (int i = 0; i < 3 * n; i++) if (pos[i] > p) p = pos[i];
        int ngen = 0; double ttft = 0; fprintf(out, "%d", qi);
        while (1) {
            const float *lg = llama_get_logits_ith(ctx, -1); int am = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[am]) am = v;
            if (!ngen) ttft = now() - t0;
            fprintf(out, " %d", am); ngen++;
            int stop = llama_vocab_is_eog(vo, am); for (int k = 0; k < neos; k++) stop |= am == eos[k];
            if (stop || ngen >= max_new) break;
            p++; int tk = am, pp[3 * 1]; pp[0] = pp[1] = pp[2] = p;
            if (run_tokens(ctx, b, &tk, pp, 1, 0, 1, 1)) break;
        }
        fprintf(out, "\n"); fflush(out);
        double dt = now() - t0, tps = ngen > 1 ? (ngen - 1) / (dt - ttft) : 0;
        printf("[%d] prompt %d tok (image %d) ttft %.2fs gen %d tok %.2fs gen_tps %.2f\n", qi + 1, n, nimg, ttft, ngen, dt, tps); fflush(stdout);
        sttft += ttft; stps += tps; nd++; free(ids); free(pos); free(emb);
    }
    { struct rusage ru; getrusage(RUSAGE_SELF, &ru);
      printf("AVG ttft %.2fs gen_tps %.2f | peak RSS(VmHWM) %ld MB | major faults %ld\n", sttft / nd, stps / nd, kb("VmHWM") / 1024, ru.ru_majflt); }
    fflush(stdout); _exit(0);
}
