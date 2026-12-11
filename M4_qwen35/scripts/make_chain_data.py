"""24-layer data for the chain experiment (all numpy reference = HF-equivalent, cos 0.99999976).

1) calib: for the 10 calib sequences (work/hidden/tokens_p?.npy) run the reference through all 24 layers and
   save per-layer decode-step records -> $CHAIN/calib/L??_steps.npy (2 steps / sequence = 20, same as before)
2) eval: HELD-OUT prompts, HF greedy N_NEW tokens, then reference per-layer hidden for every position
   -> $CHAIN/eval/e?.npz  (tokens, n_prompt, h[25,T,1024] (h[0]=embedding, h[i+1]=layer i output), top5 fp32)
Sanity: reference argmax at generated positions must equal HF greedy tokens.

Run: docker run --rm -v $M4:/m4 qwen35-env:v1 python /m4/scripts/make_chain_data.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/m4/scripts")
import ref_blocks as R  # noqa: E402

CHAIN = Path(os.environ.get("CHAIN", "/m4/work/chain"))
RICH = os.environ.get("CALIB_RICH") == "1"
SKIP_EVAL = os.environ.get("SKIP_EVAL") == "1"


def rec_pos(T):
    return {3, 4, 6, T // 4, T // 2, 3 * T // 4, T - 1} if RICH else {T // 2, T - 1}
EVAL_PROMPTS = [
    "대한민국에서 가장 높은 산은 어디야?",
    "에어컨 온도를 26도로 맞춰줘.",
    "주말에 가족과 할 만한 활동을 추천해줘.",
    "물은 몇 도에서 끓어?",
    "'사과'를 영어로 뭐라고 해?",
]
N_NEW = 24
LT = R.CFG["layer_types"]


def run_layer(L, p, hin, record_steps=False):
    """hin [T,1024] -> hout [T,1024]; optionally decode-step records at T//2, T-1"""
    T = hin.shape[0]
    ys, steps = [], []
    if LT[L] == "linear_attention":
        cs, S = np.zeros((R.CONV_DIM, R.KCONV - 1), np.float32), np.zeros((R.NH, R.DK, R.DV), np.float32)
        for t in range(T):
            rec = record_steps and t in rec_pos(T)
            if rec:
                steps.append(dict(x=hin[t], conv=cs.copy(), S=S.copy()))
            y, cs, S = R.lin_step(p, hin[t], cs, S)
            if rec:
                steps[-1].update(y=y, conv_new=cs.copy(), S_new=S.copy())
            ys.append(y)
    else:
        pk, pv = np.zeros((R.NKV, 0, R.HD), np.float32), np.zeros((R.NKV, 0, R.HD), np.float32)
        for t in range(T):
            c, s = R.rope_cs(t)
            y, k, v = R.full_step(p, hin[t], c, s, pk, pv)
            if record_steps and t in rec_pos(T):
                steps.append(dict(x=hin[t], pos=t, past_k=pk.copy(), past_v=pv.copy(), y=y, k=k, v=v))
            pk = np.concatenate([pk, k[:, None]], 1)
            pv = np.concatenate([pv, v[:, None]], 1)
            ys.append(y)
    return np.stack(ys).astype(np.float32), steps


def main():
    (CHAIN / "calib").mkdir(parents=True, exist_ok=True)
    (CHAIN / "eval").mkdir(parents=True, exist_ok=True)
    emb = R.W("model.language_model.embed_tokens.weight")  # [V,1024] tied
    normw = R.W("model.language_model.norm.weight")

    if SKIP_EVAL:
        hc = [emb[np.load(f"/m4/work/hidden/tokens_p{i}.npy")] for i in range(10)]
        for L in range(24):
            p = R.load_layer(L)
            steps = []
            for i in range(10):
                hc[i], st = run_layer(L, p, hc[i], record_steps=True)
                steps += st
            np.save(CHAIN / "calib" / f"L{L:02d}_steps.npy", np.array(steps, dtype=object), allow_pickle=True)
            print("layer", L, "steps", len(steps), flush=True)
        return
    # ---- eval token generation (HF greedy) ----
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(16)
    tok = AutoTokenizer.from_pretrained(R.MODEL)
    model = AutoModelForCausalLM.from_pretrained(R.MODEL, torch_dtype=torch.float32).eval()
    evals = []
    for p in EVAL_PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=N_NEW, do_sample=False)
        evals.append(dict(prompt=p, tokens=out[0].numpy(), n_prompt=int(ids.shape[1]),
                          answer=tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
        print(p, "->", evals[-1]["answer"].replace("\n", " "), flush=True)
    del model

    calib_seqs = [np.load(f"/m4/work/hidden/tokens_p{i}.npy") for i in range(10)]
    hc = [emb[s] for s in calib_seqs]
    he = [[emb[e["tokens"]]] for e in evals]
    for L in range(24):
        p = R.load_layer(L)
        steps = []
        for i in range(10):
            hc[i], st = run_layer(L, p, hc[i], record_steps=True)
            steps += st
        np.save(CHAIN / "calib" / f"L{L:02d}_steps.npy", np.array(steps, dtype=object), allow_pickle=True)
        for e in he:
            e.append(run_layer(L, p, e[-1])[0])
        print("layer", L, LT[L], "done", flush=True)

    rep = []
    for e, hs in zip(evals, he):
        h = np.stack(hs)  # [25,T,1024]
        fin = R.rms(h[-1], normw)
        logits = fin @ emb.T
        top5 = np.argsort(-logits, -1)[:, :5]
        n0, toks = e["n_prompt"], e["tokens"]
        match = float(np.mean(top5[n0 - 1:-1, 0] == toks[n0:]))
        rep.append(dict(prompt=e["prompt"], answer=e["answer"], T=int(len(toks)), n_prompt=n0, ref_vs_hf_greedy_top1=match))
        np.savez(CHAIN / "eval" / f"e{len(rep) - 1}.npz", tokens=toks, n_prompt=n0, h=h, top5=top5)
    # hook cross-check for the old captured layers
    cc = {}
    for L in (0, 3, 20, 23):
        ref_out = np.load(f"/m4/work/hidden/L{L:02d}_p0_out.npy")[0]
        # recompute calib seq 0 quickly is expensive; compare via steps of layer L (seq0 step0 is pos T//2)
        st = np.load(CHAIN / "calib" / f"L{L:02d}_steps.npy", allow_pickle=True)[0]
        T = ref_out.shape[0]
        cc[L] = R.cos_sim(st["y"], ref_out[T // 2])
    out = dict(eval=rep, calib_vs_hfhook_cos=cc)
    (CHAIN / "data_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
