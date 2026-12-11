"""Kanana chain data: calib steps for all 32 layers + held-out eval references (+ HF-equivalence check) + prefix cache.
Run: docker run --rm -v $M5:/m5 qwen35-env:v1 python /m5/scripts/make_chain_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/m5/scripts")
import kref as R  # noqa: E402
import kgen  # noqa: E402

CH = Path("/m5/work/chain")
EVAL_PROMPTS = [
    "대한민국에서 가장 높은 산은 어디야?",
    "에어컨 온도를 26도로 맞춰줘.",
    "주말에 가족과 할 만한 활동을 추천해줘.",
    "물은 몇 도에서 끓어?",
    "'사과'를 영어로 뭐라고 해?",
]
N_NEW = 24


def main():
    for d in ("calib", "eval"):
        (CH / d).mkdir(parents=True, exist_ok=True)
    emb = R.W("model.language_model.embed_tokens.weight")
    normw = R.W("model.language_model.norm.weight")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(16)
    tok = AutoTokenizer.from_pretrained(R.MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(R.MODEL, dtype=torch.float32, trust_remote_code=True).eval()
    evals = []
    for p in EVAL_PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        new = kgen.generate(model, ids, N_NEW, eos=())
        out = torch.cat([ids[0], torch.tensor(new)])[None]
        hf_logits = kgen.full_logits(model, out).float().numpy()
        evals.append(dict(prompt=p, tokens=out[0].numpy(), n_prompt=int(ids.shape[1]), hf_logits=hf_logits,
                          answer=tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
        print(p, "->", evals[-1]["answer"].replace("\n", " "), flush=True)
    del model
    calib = [np.load(f"/m5/work/hidden/tokens_p{i}.npy") for i in range(10)]
    seqs = [list(s) for s in calib] + [list(e["tokens"]) for e in evals]
    P = 0
    while all(len(s) > P and s[P] == seqs[0][P] for s in seqs):
        P += 1
    pfx = seqs[0][:P]
    print("common prefix", P, pfx, repr(tok.decode(pfx)))

    hc = [emb[s] for s in calib]
    he = [[emb[e["tokens"]]] for e in evals]
    hp = [emb[np.array(pfx)]]
    pc = {"tokens": np.array(pfx)}
    for L in range(R.NL):
        p = R.load_layer(L)
        steps = []
        for i in range(10):
            T = len(hc[i])
            hc[i], st = R.run_layer(L, p, hc[i], rec_pos=(T // 2, T - 1))
            steps += st
        np.save(CH / "calib" / f"L{L:02d}_steps.npy", np.array(steps, dtype=object), allow_pickle=True)
        for e in he:
            e.append(R.run_layer(L, p, e[-1])[0])
        y, st = R.run_layer(L, p, hp[-1], rec_pos=())
        # prefix KV: recompute k,v for prefix positions
        pk, pv = np.zeros((R.NKV, 0, R.HD), np.float32), np.zeros((R.NKV, 0, R.HD), np.float32)
        for t in range(P):
            c, s = R.rope_cs(t, L)
            _, k, v = R.block_step(p, hp[-1][t], c, s, pk, pv)
            pk, pv = np.concatenate([pk, k[:, None]], 1), np.concatenate([pv, v[:, None]], 1)
        pc[f"L{L}_K"], pc[f"L{L}_V"] = pk, pv
        hp.append(y)
        pc[f"h{L + 1}"] = y
        print("layer", L, R.LT[L], flush=True)
    pc["h0"] = hp[0]
    np.savez(CH / "prefix_cache.npz", **pc)
    rep = []
    for i, (e, hs) in enumerate(zip(evals, he)):
        h = np.stack(hs)
        logits = R.rms(h[-1], normw) @ emb.T
        n0, toks = e["n_prompt"], e["tokens"]
        rep.append(dict(prompt=e["prompt"], answer=e["answer"], T=int(len(toks)), n_prompt=n0,
                        ref_vs_hf_greedy_top1=float(np.mean(logits[n0 - 1:-1].argmax(-1) == toks[n0:])),
                        ref_vs_hf_logits_cos_min=float(min(R.cos_sim(logits[t], e["hf_logits"][t]) for t in range(len(toks))))))
        np.savez(CH / "eval" / f"e{i}.npz", tokens=toks, n_prompt=n0, h=h)
    out = dict(eval=rep, prefix=[int(t) for t in pfx])
    (CH / "data_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
