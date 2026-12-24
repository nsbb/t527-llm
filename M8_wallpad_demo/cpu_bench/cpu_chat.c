// 월패드 데모 앱용 CPU 실행기 (llama.cpp). NPU 실행기(kanana_runner KCHAT 모드)와 같은 stdin/stdout 약속:
//   시작:  "READY V=<vocab> CTX=<ctx> PFX=0 T=1 PID=<pid>"
//   입력:  stdin 한 줄 = 프롬프트 토큰 id들 (앱이 chat.json 템플릿 + 토크나이저로 만듦)
//   출력:  토큰마다 "T id", 끝에 "E ngen sec passes accepted nprompt prompt_sec", 너무 길면 "X toolong n ctx"
//   SIGUSR1 → 지금 토큰까지만 내고 E (모델은 그대로)
// usage: cpu_chat <모델 폴더(model.gguf)> <무시> <무시> <무시> <max_new>    (앱이 NPU 실행기와 같은 인자로 부름)
// env: KTH=스레드 수(기본 4), KCTX=문맥(기본 512), KEOS=끝 토큰 id (쉼표 구분, llama.cpp EOG 외 추가)
// 이전 대화와 같은 앞부분은 KV를 다시 계산하지 않음 (기억 켜고 대화를 이어 갈 때 TTFT 단축)
#include "llama.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static volatile sig_atomic_t g_stop = 0;
static void on_stop(int s) { (void)s; g_stop = 1; }
static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)u; if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: cpu_chat <dir> x x x <max_new>\n"); return 1; }
    int max_new = argc > 5 ? atoi(argv[5]) : 64;
    int th = getenv("KTH") ? atoi(getenv("KTH")) : 4, CTX = getenv("KCTX") ? atoi(getenv("KCTX")) : 512;
    int eos[16], neos = 0;
    if (getenv("KEOS")) { char *p = getenv("KEOS"), *e; for (long v = strtol(p, &e, 10); e != p && neos < 16; v = strtol(p, &e, 10)) { eos[neos++] = (int)v; p = *e ? e + 1 : e; } }
    llama_log_set(quiet, NULL);
    llama_backend_init();
    char path[1024]; snprintf(path, sizeof path, "%s/model.gguf", argv[1]);
    struct llama_model_params mp = llama_model_default_params();
    struct llama_model *m = llama_model_load_from_file(path, mp); if (!m) { printf("X loadfail %s\n", path); fflush(stdout); return 2; }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = CTX; cp.n_batch = CTX; cp.n_ubatch = CTX; cp.n_threads = th; cp.n_threads_batch = th;
    struct llama_context *ctx = llama_init_from_model(m, cp); if (!ctx) { printf("X ctxfail\n"); fflush(stdout); return 3; }
    llama_memory_t mem = llama_get_memory(ctx);
    const struct llama_vocab *vo = llama_model_get_vocab(m); int V = llama_vocab_n_tokens(vo);
    {   // 예열: 가중치를 저장장치에서 미리 읽어 둠 (안 하면 첫 질문 TTFT에 파일 읽기 수 초가 섞임)
        llama_token w[8] = {0}; llama_decode(ctx, llama_batch_get_one(w, 8)); llama_decode(ctx, llama_batch_get_one(w, 1));
        llama_memory_clear(mem, 1);
    }
    signal(SIGUSR1, on_stop);
    { sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGUSR1); sigprocmask(SIG_UNBLOCK, &ss, NULL); }   // ART가 막아 둔 SIGUSR1 상속 → 풀기
    printf("READY V=%d CTX=%d PFX=0 T=1 PID=%d\n", V, CTX, (int)getpid()); fflush(stdout);
    static char lb[65536]; static llama_token cids[4096], kv[4096]; int nkv = 0;   // kv = 지금 KV 캐시에 든 토큰
    while (fgets(lb, sizeof lb, stdin)) {
        g_stop = 0;
        int n = 0; char *pp = lb, *e;
        for (long v = strtol(pp, &e, 10); e != pp && n < 4096; v = strtol(pp, &e, 10)) { cids[n++] = (int)v; pp = e; }
        if (n < 1) { printf("X empty\n"); fflush(stdout); continue; }
        if (n + 8 >= CTX) { printf("X toolong %d %d\n", n, CTX); fflush(stdout); continue; }
        double t0 = now();
        int c = 0; while (c < nkv && c < n - 1 && kv[c] == cids[c]) c++;   // 같은 앞부분 재사용 (마지막 1개는 로짓 때문에 다시 계산)
        llama_memory_seq_rm(mem, 0, c, -1); nkv = c;
        if (llama_decode(ctx, llama_batch_get_one(cids + c, n - c))) { printf("X decodefail\n"); fflush(stdout); llama_memory_clear(mem, 1); nkv = 0; continue; }
        memcpy(kv + c, cids + c, sizeof(llama_token) * (n - c)); nkv = n;
        double tp = now() - t0; int ngen = 0, passes = 1;
        while (1) {
            const float *lg = llama_get_logits_ith(ctx, -1); int a = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[a]) a = v;
            printf("T %d\n", a); fflush(stdout); ngen++;
            int stop = llama_vocab_is_eog(vo, a); for (int k = 0; k < neos; k++) stop |= a == eos[k];
            if (stop || ngen >= max_new || nkv + 1 >= CTX || g_stop) break;
            llama_token tk = a; if (llama_decode(ctx, llama_batch_get_one(&tk, 1))) break;
            kv[nkv++] = a; passes++;
        }
        printf("E %d %.3f %d 0 %d %.3f\n", ngen, now() - t0, passes, n, tp); fflush(stdout);
    }
    return 0;
}
