"""표준 디코더(Llama/Qwen2 계열) HF 모델 → T527 보드용 전부 (HCX 이식 스크립트의 일반화).
층별 T토큰 ATT/MLP ONNX + calib, host.bin, 르엘 프롬프트, TF 정답, 초안 corpus.
  - q/k/v bias 지원 (Qwen2.5), q/k RMSNorm 있으면 사용·없으면 identity
  - 프롬프트: 모델 자신의 채팅 템플릿, 시스템 메시지 없이 사용자 발화만 (템플릿이 기본 시스템 문장을 넣으면 그대로)
  - 고정 prefix = 르엘 220 프롬프트 전체의 공통 앞부분 (fp32 K/V를 host.bin에 미리 계산)
  - calib: 르엘이 아닌 NLU 학습 발화 + 모델 자신의 greedy 답, 모든 위치를 덮는 창
  - 초안 corpus: 르엘이 아닌 학습 발화에 모델이 낸 greedy 답
usage (Docker qwen35-env:gpu --gpus all, -v M5:/m5 -v M6:/m6 -v M2:/m2):
  python3 make_board.py --name qwen25 --model /m2/work/models/qwen2.5-0.5b-instruct [--T 4 --ctx 128]
출력: /m5/work/<name>/board_pf<T>/ , /m5/work/chain/onnx_<name>pf<T>/LxxA|LxxM"""
import argparse, json, random, struct, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/m5/scripts")
import make_block_onnx as MB, make_split_onnx as MS, make_prefill_onnx as MP  # noqa
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--T", type=int, default=4); ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--nseq", type=int, default=40); ap.add_argument("--stride", type=int, default=6)
ap.add_argument("--ncorpus", type=int, default=300); ap.add_argument("--maxnew", type=int, default=64)
a = ap.parse_args(); T, CTX = a.T, a.ctx
torch.set_num_threads(16)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, trust_remote_code=True).to(DEV).eval()
cfg = model.config
D, NQ, NKV, NL, V = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.num_hidden_layers, cfg.vocab_size
HD = getattr(cfg, "head_dim", None) or D // NQ
EPS = cfg.rms_norm_eps
rp = getattr(cfg, "rope_parameters", None)
THETA = rp["rope_theta"] if rp and "rope_theta" in rp else cfg.rope_theta
for m in (MB, MS, MP):
    for k, v in dict(D=D, NQ=NQ, NKV=NKV, HD=HD, EPS=EPS).items():
        if hasattr(m, k):
            setattr(m, k, v)
P0 = {k for k in model.model.layers[0].state_dict()}
QKNORM = "self_attn.q_norm.weight" in P0
BIAS = "self_attn.q_proj.bias" in P0
if not QKNORM:
    MB.G.rms_orig = MB.G.rms

    def _rms(self, x, w, tag):
        return x if tag in ("qn", "kn") else MB.G.rms_orig(self, x, w, tag)
    MB.G.rms = _rms
CURB = {}
_lin = MB.G.linear


def _linear(self, x, w, tag):
    y = _lin(self, x, w, tag)
    b = CURB.get(tag)
    return y if b is None else self.op("Add", [y, self.c(f"{tag}_bias_{self.n}", b.astype(np.float32))])


MB.G.linear = _linear
gc = model.generation_config
eos = gc.eos_token_id if gc.eos_token_id is not None else cfg.eos_token_id
eos = eos if isinstance(eos, list) else [eos]
for t_ in ("<|im_end|>", "<|endoftext|>", "<|endofturn|>"):
    if t_ in tok.get_vocab():
        eos.append(tok.convert_tokens_to_ids(t_))
EOS = sorted({int(e) for e in eos})[:4]
print("cfg", dict(D=D, NQ=NQ, NKV=NKV, HD=HD, NL=NL, V=V, EPS=EPS, THETA=THETA, QKNORM=QKNORM, BIAS=BIAS, EOS=EOS), flush=True)
OUT = Path(f"/m5/work/{a.name}/board_pf{T}"); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(f"/m5/work/chain/onnx_{a.name}pf{T}")
inv = 1.0 / (THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))


def cs_half(pos):
    ang = pos * inv
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rms(x, w):
    x = x.astype(np.float32)
    return (w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS))).astype(np.float32)


def rope_rows(k, n0=0):
    out = np.empty_like(k)
    for t in range(len(k)):
        c, s = cs_half(n0 + t); c = np.concatenate([c, c]); s = np.concatenate([s, s])
        x = k[t]; rot = np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)
        out[t] = x * c + rot * s
    return out


def layer_P(L):
    P = {k: v.float().cpu().numpy() for k, v in model.model.layers[L].state_dict().items()}
    if not QKNORM:
        P["self_attn.q_norm.weight"] = P["self_attn.k_norm.weight"] = np.ones(HD, np.float32)
    return P


def ids_of(u):
    kw = dict(enable_thinking=False) if "enable_thinking" in (tok.chat_template or "") else {}
    s = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, **kw)
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def greedy(ids, n):
    out = model.generate(torch.tensor([ids], device=DEV), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=DEV),
                         max_new_tokens=n, do_sample=False, eos_token_id=EOS, pad_token_id=EOS[0])
    return out[0, len(ids):].tolist()


rows = json.load(open("/m5/results/leel/rows.json"))
leel = [ids_of(r["utt"]) for r in rows]
PFX = 0
while all(len(s) > PFX and s[PFX] == leel[0][PFX] for s in leel):
    PFX += 1
PFXT = leel[0][:PFX]
print("prefix", PFX, repr(tok.decode(PFXT)), flush=True)

# ---------- 르엘: 프롬프트 + FP32 greedy 정답 ----------
ref = []
if (OUT / "fp32ref.json").exists():   # 재실행 시 FP32 정답 재사용
    ref = json.load(open(OUT / "fp32ref.json")); leel_done = True
else:
    leel_done = False
for i, s in enumerate([] if leel_done else leel):
    new = greedy(s, max(1, min(a.maxnew, CTX - 2 * T - len(s))))
    ref.append(dict(prompt=s, new=new))
    if i % 40 == 0:
        print("ref", i, len(s), repr(tok.decode(new)[:50]), flush=True)
json.dump(ref, open(OUT / "fp32ref.json", "w"))
with open(OUT / "prompts_leel.bin", "wb") as f:
    f.write(struct.pack("<i", len(leel)))
    for s in leel:
        f.write(struct.pack("<i", len(s))); f.write(np.array(s, np.int32).tobytes())
with open(OUT / "tf.bin", "wb") as f:
    f.write(struct.pack("<i", len(ref)))
    for r in ref:
        s = r["prompt"] + r["new"]; f.write(struct.pack("<ii", len(s), len(r["prompt"]))); f.write(np.array(s, np.int32).tobytes())
print("leel max len", max(len(r["prompt"]) + len(r["new"]) for r in ref), "max prompt", max(map(len, leel)), flush=True)

# ---------- 학습 발화 (르엘 근접 중복 제거된 SFT 발화) → calib + 초안 corpus ----------
random.seed(3)
pool = [r["utt"] for r in json.load(open("/m6/work/sft/train.json"))]
random.shuffle(pool)
cal_utts, cor_utts = pool[: a.nseq], pool[a.nseq: a.nseq + a.ncorpus]
corp = []
for u in ([] if (OUT / "draft.bin").exists() else cor_utts):
    corp += greedy(ids_of(u), a.maxnew) + [EOS[0]]
if corp:
    np.array([len(corp)] + corp, np.int32).tofile(OUT / "draft.bin")
print("draft corpus", len(corp), "tokens from", len(cor_utts), "utterances", flush=True)
seqs = []
for u in cal_utts:
    s = ids_of(u); s = s + greedy(s, 40); seqs.append(s[: CTX - T])
xs = []
with torch.no_grad():
    for s in seqs:
        hs = model(torch.tensor([s], device=DEV), output_hidden_states=True).hidden_states
        xs.append([h[0].float().cpu().numpy() for h in hs])
wins = []
for i, s in enumerate(seqs):
    for st in range(PFX + i % a.stride, len(s), a.stride):
        wins.append((i, st, min(T, len(s) - st)))
print("calib seqs", len(seqs), "windows", len(wins), flush=True)

# ---------- 층별 ONNX + calib + 검증 ----------
names = ["h", "cos", "sin", "past_k", "past_v", "mask"]
Lp = CTX - T
pk_all = np.zeros((NL, NKV, PFX, HD), np.float32); pv_all = np.zeros_like(pk_all); NEGS = []
for L in range(NL):
    P = layer_P(L)
    CURB.clear()
    if BIAS:
        CURB.update(q=P["self_attn.q_proj.bias"], k=P["self_attn.k_proj.bias"], v=P["self_attn.v_proj.bias"])
    da, dm = ROOT / f"L{L:02d}a", ROOT / f"L{L:02d}m"
    sa = MS.save(*MP.build_att_T(P, CTX, T), da, f"{a.name}_L{L}_attT{T}")
    CURB.clear()
    sm = MS.save(*MP.build_mlp_T(P, T), dm, f"{a.name}_L{L}_mlpT{T}")
    for d in (da, dm):
        (d / "calib").mkdir(exist_ok=True)
    bk = P.get("self_attn.k_proj.bias", 0.0); bv = P.get("self_attn.v_proj.bias", 0.0)
    la, lm, worst, KV = [], [], 1.0, {}
    bq = P.get("self_attn.q_proj.bias", 0.0); rmin = 1e9
    for i, s in enumerate(seqs):
        h = rms(xs[i][L], P["input_layernorm.weight"])
        Kr = (h @ P["self_attn.k_proj.weight"].T + bk).reshape(len(s), NKV, HD)
        if QKNORM:
            Kr = rms(Kr, P["self_attn.k_norm.weight"])
        K = rope_rows(Kr)
        Vv = (h @ P["self_attn.v_proj.weight"].T + bv).reshape(len(s), NKV, HD)
        KV[i] = (K, Vv, h)
        Qr = (h @ P["self_attn.q_proj.weight"].T + bq).reshape(len(s), NQ, HD)
        if QKNORM:
            Qr = rms(Qr, P["self_attn.q_norm.weight"])
        Q = rope_rows(Qr); Kx = np.repeat(K, NQ // NKV, axis=1)
        sc = np.einsum("qhd,khd->hqk", Q, Kx) / np.sqrt(HD)
        sc = np.where(np.tril(np.ones((len(s), len(s)), bool))[None], sc, -np.inf)
        rmin = min(rmin, float(sc[:, PFX:].max(-1).min()))
        if i == 0:
            pk_all[L] = K[:PFX].transpose(1, 0, 2); pv_all[L] = Vv[:PFX].transpose(1, 0, 2)
    NEG = min(MP.MASK_NEG, float(np.floor(rmin - 30.0)))
    NEGS.append(NEG)
    for si, (i, st, n) in enumerate(wins):
        K, Vv, H = KV[i]; x = xs[i][L]
        f = dict(h=np.zeros((1, T, D), np.float32), cos=np.zeros((1, T, 1, HD // 2), np.float32), sin=np.zeros((1, T, 1, HD // 2), np.float32),
                 past_k=np.zeros((1, NKV, Lp, HD), np.float32), past_v=np.zeros((1, NKV, Lp, HD), np.float32), mask=np.full((1, 1, T, CTX), NEG, np.float32))
        f["h"][0, :n] = H[st:st + n]
        for r in range(T):
            c, s_ = cs_half(st + min(r, n - 1)); f["cos"][0, r, 0], f["sin"][0, r, 0] = c, s_
            f["mask"][0, 0, r, :st] = 0; f["mask"][0, 0, r, Lp:Lp + min(r, n - 1) + 1] = 0
        f["past_k"][0, :, :st] = K[:st].transpose(1, 0, 2); f["past_v"][0, :, :st] = Vv[:st].transpose(1, 0, 2)
        o, = sa.run(["o"], f)
        x1 = x[st:st + n] + o[0, :n]
        hh = np.zeros((1, T, D), np.float32); hh[0, :n] = rms(x1, P["post_attention_layernorm.weight"])
        dd, = sm.run(["d"], dict(hh=hh))
        y = x1 + dd[0, :n]
        if L + 1 < NL:
            ref_y = xs[i][L + 1][st:st + n]
            for r in range(n):
                worst = min(worst, float(np.dot(y[r], ref_y[r]) / (np.linalg.norm(y[r]) * np.linalg.norm(ref_y[r]) + 1e-9)))
        for k_ in names:
            np.save(da / "calib" / f"s{si:03d}_{k_}.npy", f[k_])
        np.save(dm / "calib" / f"s{si:03d}_hh.npy", hh)
        la.append(" ".join(f"{da}/calib/s{si:03d}_{k_}.npy" for k_ in names)); lm.append(f"{dm}/calib/s{si:03d}_hh.npy")
    (da / "calib" / "dataset_abs.txt").write_text("\n".join(la) + "\n"); (dm / "calib" / "dataset_abs.txt").write_text("\n".join(lm) + "\n")
    print(json.dumps(dict(layer=L, calib=len(wins), onnx_vs_hf_worst_cos=round(worst, 6), row_max_min=round(rmin, 1), mask_neg=NEG)), flush=True)

# ---------- host.bin (kanana_runner 형식, hdr[9..12] = EOS) ----------
hdr = np.zeros(16, np.int32)
hdr[:8] = [0x4B4E4E41, V, D, NL, CTX, PFX, HD, NKV]; hdr[8] = np.frombuffer(np.float32(EPS).tobytes(), np.int32)[0]; hdr[9:9 + len(EOS)] = EOS
win = np.stack([layer_P(L)["input_layernorm.weight"] for L in range(NL)]).astype(np.float32)
wpost = np.stack([layer_P(L)["post_attention_layernorm.weight"] for L in range(NL)]).astype(np.float32)
rc = np.zeros((NL, CTX, HD // 2), np.float32); rs = np.zeros_like(rc)
for t in range(CTX):
    rc[:, t], rs[:, t] = cs_half(t)
assert cfg.tie_word_embeddings, "실행기는 임베딩 = lm_head 공유만 지원"
emb = model.model.embed_tokens.weight.detach().float().cpu().numpy().astype(np.float16)
with open(OUT / "host.bin", "wb") as f:
    for arr in (hdr, model.model.norm.weight.detach().float().cpu().numpy(), win, wpost, rc, rs, pk_all, pv_all, emb):
        f.write(np.ascontiguousarray(arr).tobytes())
json.dump(dict(name=a.name, model=a.model, NL=NL, T=T, CTX=CTX, PFX=PFX, EOS=EOS, ITER=len(wins), MASK_NEG=NEGS), open(OUT / "meta.json", "w"))
print("host.bin", (OUT / "host.bin").stat().st_size, "ITER", len(wins), flush=True)
