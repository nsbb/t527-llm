// llama.cpp CPU 실행기: NPU 실행기(kanana_runner)와 같은 prompts.bin(토큰 id)을 그대로 넣고 greedy 생성 → 답 id + TTFT/TPS/메모리.
// usage: cpu_ids <model.gguf> <prompts.bin> <out.txt> <count> <max_new> <threads> [eos ids...]
// prompts.bin = int32 np, {n, ids[n]}*np   (out 줄 = "idx id id ...", kanana_runner 출력과 같은 형식)
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long kb(const char *key) { FILE *f = fopen("/proc/self/status", "r"); char l[256]; long v = -1; size_t k = strlen(key);
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, k)) { v = atol(l + k + 1); break; } fclose(f); return v; }
int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 1; }
    int cnt = atoi(argv[4]), max_new = atoi(argv[5]), th = atoi(argv[6]); int eos[8], neos = 0;
    for (int i = 7; i < argc && neos < 8; i++) eos[neos++] = atoi(argv[i]);
    llama_backend_init();
    double tl = now();
    struct llama_model_params mp = llama_model_default_params(); mp.load_mode = getenv("CPU_MMAP") ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;   // RAM 디스크 파일과 중복을 피하려고 읽어 들인 뒤 파일을 지움 (CPU_RM=1)
    struct llama_model *m = llama_model_load_from_file(argv[1], mp); if (!m) { fprintf(stderr, "load fail\n"); return 2; }
    struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = 512; cp.n_threads = th; cp.n_threads_batch = th;
    struct llama_context *ctx = llama_init_from_model(m, cp); if (!ctx) { fprintf(stderr, "ctx fail\n"); return 3; }
    if (getenv("CPU_RM")) unlink(argv[1]);
    const struct llama_vocab *vo = llama_model_get_vocab(m); int V = llama_vocab_n_tokens(vo);
    printf("load %.2fs threads %d RSS %ld MB\n", now() - tl, th, kb("VmRSS") / 1024);
    FILE *pf = fopen(argv[2], "rb"); int np; fread(&np, 4, 1, pf); FILE *out = fopen(argv[3], "w");
    double sttft = 0, stps = 0; int nd = 0;
    for (int pi = 0; pi < np && pi < cnt; pi++) {
        int n; fread(&n, 4, 1, pf); llama_token *ids = (llama_token *)malloc(4 * (n + max_new + 1)); fread(ids, 4, n, pf);
        llama_memory_clear(llama_get_memory(ctx), 1);
        double t0 = now();
        if (llama_decode(ctx, llama_batch_get_one(ids, n))) { fprintf(stderr, "decode fail\n"); return 4; }
        int ngen = 0; double ttft = 0; fprintf(out, "%d", pi);
        while (1) {
            const float *lg = llama_get_logits_ith(ctx, -1); int a = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[a]) a = v;
            if (!ngen) ttft = now() - t0;
            fprintf(out, " %d", a); ngen++;
            int stop = llama_vocab_is_eog(vo, a); for (int e = 0; e < neos; e++) stop |= a == eos[e];
            if (stop || ngen >= max_new) break;
            llama_token tk = a; if (llama_decode(ctx, llama_batch_get_one(&tk, 1))) break;
        }
        fprintf(out, "\n"); fflush(out);
        double dt = now() - t0, tps = ngen > 1 ? (ngen - 1) / (dt - ttft) : 0;
        printf("[%d] prompt %d tok ttft %.2fs gen %d tok %.2fs gen_tps %.2f\n", pi + 1, n, ttft, ngen, dt, tps); fflush(stdout);
        sttft += ttft; stps += tps; nd++; free(ids);
    }
    { struct rusage ru; getrusage(RUSAGE_SELF, &ru);
      printf("AVG ttft %.2fs gen_tps %.2f | peak RSS(VmHWM) %ld MB | major faults %ld\n", sttft / nd, stps / nd, kb("VmHWM") / 1024, ru.ru_majflt); }
    return 0;
}
