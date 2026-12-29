// 월패드 데모 앱용 CPU 실행기 (llama.cpp). NPU 실행기(kanana_runner KCHAT 모드)와 같은 stdin/stdout 약속:
//   시작:  "READY V=<vocab> CTX=<ctx> PFX=0 T=1 PID=<pid>"
//   입력:  stdin 한 줄 = 프롬프트 토큰 id들 (앱이 chat.json 템플릿 + 토크나이저로 만듦)
//   출력:  토큰마다 "T id", 끝에 "E ngen sec passes accepted nprompt prompt_sec", 너무 길면 "X toolong n ctx"
//   SIGUSR1 → 지금 토큰까지만 내고 E (모델은 그대로)
// usage: cpu_chat <모델 폴더(model.gguf)> <무시> <무시> <무시> <max_new>    (앱이 NPU 실행기와 같은 인자로 부름)
// env: KTH=스레드 수(기본 4), KCTX=문맥(기본 512), KEOS=끝 토큰 id (쉼표 구분, llama.cpp EOG 외 추가)
// 이전 대화와 같은 앞부분은 KV를 다시 계산하지 않음 (기억 켜고 대화를 이어 갈 때 TTFT 단축)
// 사진 (VLM, Kanana qwen3vl GGUF — M9_vlm/gguf):
//   stdin "I <emb.f32 경로>" = 이미지 임베딩(49x1280, 이미지 인코더 출력) 등록 → "IMG ok <행 수>"
//   프롬프트의 이미지 토큰(128020) 자리에 임베딩 행을 차례로 넣고, 위치는 원본 Kanana mRoPE 규칙을 따름
//   (이미지 시작 위치 p → 행 r·열 c 토큰은 (t,h,w) = (p, p+r, p+c), 이미지 뒤 텍스트는 p+7 부터). 사진을 바꾸면 KV 재사용을 끊음
//   stdin "V <pv.f32 경로>" = pixel_values(196x1536)를 이 프로세스 안에서 이미지 인코더(model.gguf 안 v.* 또는 <dir>/vis.gguf, ggml)로 계산해 등록
//     → "IMG ok <행 수> load <초> run <초>". vis.gguf 는 첫 사진 때 한 번 읽고 계속 둠 (M9_vlm/gguf/vis_gguf.h)
#include "llama.h"
#include "vis_gguf.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#define IMG_TOK 128020
#define IMG_G 7   // 224px → 14x14 패치 → 2x2 병합 → 7x7 = 49 토큰
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static volatile sig_atomic_t g_stop = 0;
static void on_stop(int s) { (void)s; g_stop = 1; }
static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)u; if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }
static float *g_img = NULL; static int g_img_rows = 0, g_embd = 0;

// 토큰 id 열 → 위치 4축 (t,h,w,0). 텍스트는 세 축이 같은 값. 반환 = 다음 위치
static int make_pos(const llama_token *ids, int n, int (*pos)[4]) {
    int p = 0;
    for (int i = 0; i < n; ) {
        if (ids[i] == IMG_TOK) {
            int j = i; while (j < n && ids[j] == IMG_TOK) j++;
            for (int k = i; k < j; k++) { int r = (k - i) / IMG_G, c = (k - i) % IMG_G; pos[k][0] = p; pos[k][1] = p + r; pos[k][2] = p + c; pos[k][3] = 0; }
            p += IMG_G; i = j;
        } else { pos[i][0] = pos[i][1] = pos[i][2] = p; pos[i][3] = 0; p++; i++; }
    }
    return p;
}

// ids[a..e) 처리. 텍스트 구간은 토큰 id, 이미지 구간은 임베딩 행으로 나눠 차례로. 마지막 토큰 logits 출력
static int decode_range(struct llama_context *ctx, struct llama_batch_ext *b, const llama_token *ids, int (*pos)[4], int a, int e) {
    for (int i = a; i < e; ) {
        int img = ids[i] == IMG_TOK, j = i;
        while (j < e && (ids[j] == IMG_TOK) == img) j++;
        if (img && !g_img) return -20;
        int r0 = 0; if (img) while (i - r0 - 1 >= 0 && ids[i - r0 - 1] == IMG_TOK) r0++;   // 이미지 블록 안 시작 행
        llama_batch_ext_clear(b);
        for (int k = i; k < j; k++) {
            int idx;
            if (img) {
                int r = r0 + (k - i); if (r >= g_img_rows) return -21;
                struct llama_embd ed = { g_img + (size_t)r * g_embd, 1, (size_t)g_embd };
                idx = llama_batch_ext_add_embd(b, 0, ed);
            } else idx = llama_batch_ext_add_token(b, 0, ids[k]);
            if (idx < 0) return -22;
            llama_pos pp[4] = { pos[k][0], pos[k][1], pos[k][2], pos[k][3] };
            llama_batch_ext_set_pos(b, idx, pp);
            if (k == e - 1) llama_batch_ext_set_output_logits(b, idx, true);
        }
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b); if (rc) return rc;
        i = j;
    }
    return 0;
}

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
    g_embd = llama_model_n_embd(m);
    struct llama_batch_ext *bx = llama_batch_ext_init(ctx);
    {   // 예열: 가중치를 저장장치에서 미리 읽어 둠 (안 하면 첫 질문 TTFT에 파일 읽기 수 초가 섞임)
        llama_token w[8] = {0}; int wp[8][4];
        make_pos(w, 8, wp); decode_range(ctx, bx, w, wp, 0, 8);
        llama_memory_clear(mem, 1);
    }
    signal(SIGUSR1, on_stop);
    { sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGUSR1); sigprocmask(SIG_UNBLOCK, &ss, NULL); }   // ART가 막아 둔 SIGUSR1 상속 → 풀기
    int has_vis = 0;   // 이미지 인코더 있음? (vis.gguf 또는 model.gguf 안 kanana2o_vision.*) → READY 에 VIS=1
    {
        char vp[1100]; snprintf(vp, sizeof vp, "%s/vis.gguf", argv[1]);
        if (!access(vp, R_OK)) has_vis = 1;
        else { struct gguf_init_params gp = { true, NULL }; struct gguf_context *g = gguf_init_from_file(path, gp);
               if (g) { has_vis = gguf_find_key(g, "kanana2o_vision.block_count") >= 0; gguf_free(g); } }
    }
    printf("READY V=%d CTX=%d PFX=0 T=1 PID=%d VIS=%d\n", V, CTX, (int)getpid(), has_vis); fflush(stdout);
    static char lb[65536]; static llama_token cids[4096], kv[4096]; static int pos[4096][4]; int nkv = 0;   // kv = 지금 KV 캐시에 든 토큰
    while (fgets(lb, sizeof lb, stdin)) {
        g_stop = 0;
        if (lb[0] == 'V' && lb[1] == ' ') {   // 사진 pixel_values → 이 프로세스에서 이미지 인코더 → 등록
            static visg *vm = NULL; double v0 = now();
            char *fn = lb + 2; fn[strcspn(fn, "\r\n")] = 0;
            if (!vm) {   // 이미지 인코더: <dir>/vis.gguf 가 있으면 그것, 없으면 model.gguf 안의 v.* 텐서 (단일 GGUF)
                char vp[1100]; snprintf(vp, sizeof vp, "%s/vis.gguf", argv[1]);
                if (access(vp, R_OK)) snprintf(vp, sizeof vp, "%s/model.gguf", argv[1]);
                vm = visg_load(vp, th);
            }
            if (!vm) { printf("X imgfail visload\n"); fflush(stdout); continue; }
            double v1 = now(); const int gh = 2 * IMG_G, gw = 2 * IMG_G, n = gh * gw, pw = (int)vm->pe_w->ne[0], rows = n / 4;
            float *pv = (float *)malloc((size_t)n * pw * 4); FILE *f = fopen(fn, "rb");
            int ok = f && fread(pv, 4, (size_t)n * pw, f) == (size_t)n * pw; if (f) fclose(f);
            if (ok && vm->out_D == g_embd) { free(g_img); g_img = (float *)malloc((size_t)rows * g_embd * 4); g_img_rows = rows; ok = visg_encode(vm, pv, gh, gw, g_img) == 0; }
            free(pv);
            if (!ok) { g_img_rows = 0; printf("X imgfail encode %s\n", fn); fflush(stdout); continue; }
            llama_memory_clear(mem, 1); nkv = 0;
            printf("IMG ok %d load %.2f run %.2f\n", rows, v1 - v0, now() - v1); fflush(stdout); continue;
        }
        if (lb[0] == 'I' && lb[1] == ' ') {   // 사진 임베딩 등록
            char *fn = lb + 2; fn[strcspn(fn, "\r\n")] = 0;
            FILE *f = fopen(fn, "rb"); long sz = 0;
            if (f) { fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET); }
            int rows = (int)(sz / (4L * g_embd));
            if (!f || rows < 1) { printf("X imgfail %s\n", fn); fflush(stdout); if (f) fclose(f); continue; }
            free(g_img); g_img = (float *)malloc((size_t)rows * g_embd * 4); g_img_rows = rows;
            if (fread(g_img, 4, (size_t)rows * g_embd, f) != (size_t)rows * g_embd) rows = 0;
            fclose(f);
            llama_memory_clear(mem, 1); nkv = 0;   // 자리표시 토큰이 같아도 사진이 다르면 KV를 다시 계산
            printf("IMG ok %d\n", rows); fflush(stdout); continue;
        }
        int n = 0; char *pp = lb, *e;
        for (long v = strtol(pp, &e, 10); e != pp && n < 4096; v = strtol(pp, &e, 10)) { cids[n++] = (int)v; pp = e; }
        if (n < 1) { printf("X empty\n"); fflush(stdout); continue; }
        if (n + 8 >= CTX) { printf("X toolong %d %d\n", n, CTX); fflush(stdout); continue; }
        double t0 = now();
        int pnext = make_pos(cids, n, pos);
        int c = 0; while (c < nkv && c < n - 1 && kv[c] == cids[c]) c++;   // 같은 앞부분 재사용 (마지막 1개는 로짓 때문에 다시 계산)
        while (c > 0 && cids[c] == IMG_TOK) c--;                            // 이미지 블록 중간에서 자르지 않음
        llama_memory_seq_rm(mem, 0, pos[c][0], -1); nkv = c;
        int rc = decode_range(ctx, bx, cids, pos, c, n);
        if (rc) { printf("X decodefail %d\n", rc); fflush(stdout); llama_memory_clear(mem, 1); nkv = 0; continue; }
        memcpy(kv + c, cids + c, sizeof(llama_token) * (n - c)); nkv = n;
        double tp = now() - t0; int ngen = 0, passes = 1;
        while (1) {
            const float *lg = llama_get_logits_ith(ctx, -1); int a = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[a]) a = v;
            printf("T %d\n", a); fflush(stdout); ngen++;
            int stop = llama_vocab_is_eog(vo, a); for (int k = 0; k < neos; k++) stop |= a == eos[k];
            if (stop || ngen >= max_new || nkv + 1 >= CTX || g_stop) break;
            llama_token tk = a; int tp4[1][4] = {{pnext, pnext, pnext, 0}};
            if (decode_range(ctx, bx, &tk, tp4, 0, 1)) break;
            kv[nkv] = a; pos[nkv][0] = pos[nkv][1] = pos[nkv][2] = pnext; pos[nkv][3] = 0; nkv++; pnext++; passes++;
        }
        printf("E %d %.3f %d 0 %d %.3f\n", ngen, now() - t0, passes, n, tp); fflush(stdout);
    }
    return 0;
}
