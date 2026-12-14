"""HyperCLOVA X SEED 0.5B (SFT v4, Llama 구조) → T527 보드용 전부: 층별 T토큰 ATT/MLP ONNX + calib, host.bin, 르엘 프롬프트, TF 정답, 초안 corpus.
Kanana 파이프라인(make_prefill_onnx.build_att_T/build_mlp_T, kanana_runner T경로)을 그대로 쓰고 다른 점만 바꾼다:
  - q/k RMSNorm 없음, RoPE 기본형(theta 500000), vocab 110592 (임베딩 = lm_head 공유), D 1024 / 24층 / GQA 16/8 / head 128
  - 프롬프트: 시스템 프롬프트 없이 <|im_start|>user\n{발화}<|im_end|>\n<|im_start|>assistant\n  (고정 prefix = '<|im_start|>user\n')
  - calib 창: 프롬프트·응답의 모든 위치를 덮는 창 (Kanana T=4에서 창 2개만 써서 범위가 좁았던 문제 반영). 르엘 문장은 쓰지 않음
usage (Docker qwen35-env:v1, -v M5:/m5 -v M6:/m6): python3 make_hcx_board.py [--T 4 --ctx 128]"""
import argparse, json, random, struct, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/m5/scripts")
import make_block_onnx as MB, make_split_onnx as MS, make_prefill_onnx as MP  # noqa
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--T", type=int, default=4); ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--nseq", type=int, default=40); ap.add_argument("--stride", type=int, default=6); ap.add_argument("--model", default="/m6/work/hcx_sft4")
a = ap.parse_args(); T, CTX = a.T, a.ctx
torch.set_num_threads(16)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
cfg = model.config
D, NQ, NKV, HD, NL, V = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.num_hidden_layers, cfg.vocab_size
EPS, THETA = cfg.rms_norm_eps, cfg.rope_parameters["rope_theta"] if hasattr(cfg, "rope_parameters") and cfg.rope_parameters else cfg.rope_theta
for m in (MB, MS, MP):
    for k, v in dict(D=D, NQ=NQ, NKV=NKV, HD=HD).items():
        if hasattr(m, k):
            setattr(m, k, v)
MB.G.rms = lambda self, x, w, tag: x          # Llama: q/k RMSNorm 없음
EOS = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endofturn|>")] + [cfg.eos_token_id if isinstance(cfg.eos_token_id, int) else cfg.eos_token_id[0]]
print("cfg", D, NQ, NKV, HD, NL, V, EPS, THETA, "eos", EOS, flush=True)
OUT = Path(f"/m5/work/hcx/board_pf{T}"); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(f"/m5/work/chain/onnx_hcxpf{T}")

inv = 1.0 / (THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))


def cs_half(pos):
    ang = pos * inv
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rms(x, w):
    x = x.astype(np.float32)
    return (w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS))).astype(np.float32)


def rope_rows(k, n0=0):
    """k[n, H, HD] at positions n0.. (rotate_half, HF Llama)"""
    out = np.empty_like(k)
    for t in range(len(k)):
        c, s = cs_half(n0 + t); c = np.concatenate([c, c]); s = np.concatenate([s, s])
        x = k[t]; rot = np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)
        out[t] = x * c + rot * s
    return out


def layer_P(L):
    sd = model.model.layers[L].state_dict()
    P = {k: v.float().numpy() for k, v in sd.items()}
    P["self_attn.q_norm.weight"] = P["self_attn.k_norm.weight"] = np.ones(HD, np.float32)   # build_att_T 키 요구 (rms는 identity로 패치됨)
    return P


def prompt(u):
    return f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"


def ids_of(u):
    return tok(prompt(u), add_special_tokens=False).input_ids


@torch.no_grad()
def greedy(ids, n):
    out = model.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False, eos_token_id=EOS, pad_token_id=EOS[0])
    return out[0, len(ids):].tolist()


PFXT = tok("<|im_start|>user\n", add_special_tokens=False).input_ids; PFX = len(PFXT)
print("prefix", PFXT, flush=True)

# ---------- 르엘: 프롬프트 + FP32 greedy 정답 ----------
rows = json.load(open("/m5/results/leel/rows.json"))
leel = [ids_of(r["utt"]) for r in rows]
for s in leel:
    assert s[:PFX] == PFXT, (s[:6], PFXT)
ref = []
for i, s in enumerate(leel):
    new = greedy(s, min(64, CTX - 2 * T - len(s)))
    ref.append(dict(prompt=s, new=new))
    if i % 40 == 0:
        print("ref", i, len(s), repr(tok.decode(new)[:40]), flush=True)
json.dump(ref, open(OUT / "fp32ref.json", "w"))
with open(OUT / "prompts_leel.bin", "wb") as f:
    f.write(struct.pack("<i", len(leel)))
    for s in leel:
        f.write(struct.pack("<i", len(s))); f.write(np.array(s, np.int32).tobytes())
with open(OUT / "tf.bin", "wb") as f:
    f.write(struct.pack("<i", len(ref)))
    for r in ref:
        s = r["prompt"] + r["new"]; f.write(struct.pack("<ii", len(s), len(r["prompt"]))); f.write(np.array(s, np.int32).tobytes())
print("leel max len", max(len(r["prompt"]) + len(r["new"]) for r in ref), flush=True)

# ---------- 초안 corpus (학습 응답, 르엘 아님) ----------
tr = json.load(open("/m6/work/sft/train.json")) + json.load(open("/m6/work/sft/train_digits1200.json"))
corp = []
for ans in sorted({r["answer"] for r in tr}):
    corp += tok(ans, add_special_tokens=False).input_ids + [EOS[0]]
np.array([len(corp)] + corp, np.int32).tofile(OUT / "draft.bin")
print("draft corpus", len(corp), flush=True)

# ---------- calib 시퀀스 (학습 발화 + SFT 모델 자신의 답) ----------
random.seed(3)
utts = [r["utt"] for r in random.sample(json.load(open("/m6/work/sft/train.json")), a.nseq - 8)] + [r["utt"] for r in random.sample(json.load(open("/m6/work/sft/train_digits1200.json")), 8)]
seqs = []
for u in utts:
    s = ids_of(u); s = s + greedy(s, 40); seqs.append(s[: CTX - T])
xs = []
with torch.no_grad():
    for s in seqs:
        hs = model(torch.tensor([s]), output_hidden_states=True).hidden_states
        xs.append([h[0].float().numpy() for h in hs])          # xs[i][L] = layer L input
wins = []
for i, s in enumerate(seqs):
    for st in range(PFX + i % a.stride, len(s), a.stride):
        wins.append((i, st, min(T, len(s) - st)))
print("calib seqs", len(seqs), "windows", len(wins), flush=True)

# ---------- 층별 ONNX + calib + 검증 ----------
names = ["h", "cos", "sin", "past_k", "past_v", "mask"]
Lp = CTX - T
pk_all = np.zeros((NL, NKV, PFX, HD), np.float32); pv_all = np.zeros_like(pk_all)
for L in range(NL):
    P = layer_P(L)
    da, dm = ROOT / f"L{L:02d}a", ROOT / f"L{L:02d}m"
    sa = MS.save(*MP.build_att_T(P, CTX, T), da, f"hcx_L{L}_attT{T}"); sm = MS.save(*MP.build_mlp_T(P, T), dm, f"hcx_L{L}_mlpT{T}")
    for d in (da, dm):
        (d / "calib").mkdir(exist_ok=True)
    la, lm, worst = [], [], 1.0
    KV = {}
    for i, s in enumerate(seqs):
        x = xs[i][L]; h = rms(x, P["input_layernorm.weight"])
        K = rope_rows((h @ P["self_attn.k_proj.weight"].T).reshape(len(s), NKV, HD))
        Vv = (h @ P["self_attn.v_proj.weight"].T).reshape(len(s), NKV, HD)
        KV[i] = (K, Vv, h)
        if i == 0:
            pk_all[L] = K[:PFX].transpose(1, 0, 2); pv_all[L] = Vv[:PFX].transpose(1, 0, 2)
    for si, (i, st, n) in enumerate(wins):
        K, Vv, H = KV[i]; x = xs[i][L]
        f = dict(h=np.zeros((1, T, D), np.float32), cos=np.zeros((1, T, 1, HD // 2), np.float32), sin=np.zeros((1, T, 1, HD // 2), np.float32),
                 past_k=np.zeros((1, NKV, Lp, HD), np.float32), past_v=np.zeros((1, NKV, Lp, HD), np.float32), mask=np.full((1, 1, T, CTX), MP.MASK_NEG, np.float32))
        f["h"][0, :n] = H[st:st + n]
        for r in range(T):
            c, s_ = cs_half(st + min(r, n - 1)); f["cos"][0, r, 0], f["sin"][0, r, 0] = c, s_
            f["mask"][0, 0, r, :st] = 0; f["mask"][0, 0, r, Lp:Lp + min(r, n - 1) + 1] = 0
        f["past_k"][0, :, :st] = K[:st].transpose(1, 0, 2); f["past_v"][0, :, :st] = Vv[:st].transpose(1, 0, 2)
        o, = sa.run(["o"], f)
        x1 = x[st:st + n] + o[0, :n]
        hh = np.zeros((1, T, D), np.float32); hh[0, :n] = rms(x1, P["post_attention_layernorm.weight"])
        dd, = sm.run(["d"], dict(hh=hh))
        y = x1 + dd[0, :n]; ref_y = xs[i][L + 1][st:st + n] if L + 1 < NL else None
        if ref_y is not None:
            for r in range(n):
                c_ = float(np.dot(y[r], ref_y[r]) / (np.linalg.norm(y[r]) * np.linalg.norm(ref_y[r]) + 1e-9)); worst = min(worst, c_)
        for k_ in names:
            np.save(da / "calib" / f"s{si:03d}_{k_}.npy", f[k_])
        np.save(dm / "calib" / f"s{si:03d}_hh.npy", hh)
        la.append(" ".join(f"{da}/calib/s{si:03d}_{k_}.npy" for k_ in names)); lm.append(f"{dm}/calib/s{si:03d}_hh.npy")
    (da / "calib" / "dataset_abs.txt").write_text("\n".join(la) + "\n"); (dm / "calib" / "dataset_abs.txt").write_text("\n".join(lm) + "\n")
    print(json.dumps(dict(layer=L, calib=len(wins), onnx_vs_hf_worst_cos=round(worst, 6))), flush=True)

# ---------- host.bin (kanana_runner 형식, hdr[9..11] = EOS) ----------
hdr = np.zeros(16, np.int32)
hdr[:8] = [0x4B4E4E41, V, D, NL, CTX, PFX, HD, NKV]; hdr[8] = np.frombuffer(np.float32(EPS).tobytes(), np.int32)[0]; hdr[9:9 + len(EOS)] = EOS
win = np.stack([layer_P(L)["input_layernorm.weight"] for L in range(NL)]).astype(np.float32)
wpost = np.stack([layer_P(L)["post_attention_layernorm.weight"] for L in range(NL)]).astype(np.float32)
rc = np.zeros((NL, CTX, HD // 2), np.float32); rs = np.zeros_like(rc)
for t in range(CTX):
    rc[:, t], rs[:, t] = cs_half(t)
emb = model.model.embed_tokens.weight.detach().float().numpy().astype(np.float16)
assert cfg.tie_word_embeddings
with open(OUT / "host.bin", "wb") as f:
    for arr in (hdr, model.model.norm.weight.detach().float().numpy(), win, wpost, rc, rs, pk_all, pv_all, emb):
        f.write(np.ascontiguousarray(arr).tobytes())
print("host.bin", (OUT / "host.bin").stat().st_size, "ITER", len(wins), flush=True)
