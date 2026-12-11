"""Free-running greedy generation with the 24-layer T527 chain (device feeds on its own outputs).

prefill: layer-major over the prompt (same as chain_run), keeping per-layer state:
  linear -> host conv_state / S (fp32), full -> dequantized device K/V cache
decode : token by token, 42 device NB runs per token (18x(A,B) + 6xF), host state + lm_head (fp16 weights)
usage: python3 chain_generate.py e0 [n_new=16]
"""
import json
import sys
import time

import numpy as np

import chain_run as C


def prefill(h0):
    """positions < C.PFX come from the fp32 prefix cache; device runs positions PFX..T-1"""
    T = h0.shape[0]
    P = C.PFX
    h = h0
    state = {}
    for L in range(24):
        if C.LT[L] == "linear_attention":
            A, B = C.Block(f"L{L:02d}A"), C.Block(f"L{L:02d}B")
            oA, _ = A.run([dict(x=h[t][None]) for t in range(P, T)], "A")
            if P:
                cs, S = C.PC[f"L{L}_cs"].copy(), C.PC[f"L{L}_S"].copy()
            else:
                cs, S = np.zeros((6144, 3), np.float32), np.zeros((16, 128, 128), np.float32)
            og = []
            for o in oA:
                g_, cs, S = C.host_state(L, o["qkv"], o["z"], o["a"], o["b"], cs, S)
                og.append(g_)
            oB, _ = B.run([dict(x=h[t][None], og=og[t - P][None]) for t in range(P, T)], "B")
            state[L] = (cs, S)
            h = np.concatenate([C.PC[f"h{L + 1}"][:P] if P else np.zeros((0, 1024), np.float32),
                                np.stack([o["y"] for o in oB])])
        else:
            F = C.Block(f"L{L:02d}")
            zero = np.zeros((1, 2, C.CTX - 1, 256), np.float32)
            m0 = np.full((1, 1, 1, C.CTX), C.MASK_NEG, np.float32)
            m0[..., -1] = 0
            o1, _ = F.run([dict(x=h[t][None], cos=C.rope_half(t)[0], sin=C.rope_half(t)[1], past_k=zero, past_v=zero, mask=m0)
                           for t in range(P, T)], "F1")
            K = np.stack([o["k"].reshape(2, 256) for o in o1], 1)  # [2,T-P,256]
            V = np.stack([o["v"].reshape(2, 256) for o in o1], 1)
            if P:
                K, V = np.concatenate([C.PC[f"L{L}_K"], K], 1), np.concatenate([C.PC[f"L{L}_V"], V], 1)
            f2 = []
            for t in range(P, T):
                pk, pv = zero.copy(), zero.copy()
                pk[0, :, :t], pv[0, :, :t] = K[:, :t], V[:, :t]
                m = np.full((1, 1, 1, C.CTX), C.MASK_NEG, np.float32)
                m[..., :t] = 0
                m[..., -1] = 0
                c, s = C.rope_half(t)
                f2.append(dict(x=h[t][None], cos=c, sin=s, past_k=pk, past_v=pv, mask=m))
            o2, _ = F.run(f2, "F2")
            state[L] = (K, V)
            h = np.concatenate([C.PC[f"h{L + 1}"][:P] if P else np.zeros((0, 1024), np.float32),
                                np.stack([o["y"] for o in o2])])
        print(f"prefill layer {L} ok", flush=True)
    return h[-1], state


def step(x, pos, state):
    for L in range(24):
        if C.LT[L] == "linear_attention":
            oA, _ = C.Block(f"L{L:02d}A").run([dict(x=x[None])], "A")
            cs, S = state[L]
            og, cs, S = C.host_state(L, oA[0]["qkv"], oA[0]["z"], oA[0]["a"], oA[0]["b"], cs, S)
            state[L] = (cs, S)
            x = C.Block(f"L{L:02d}B").run([dict(x=x[None], og=og[None])], "B")[0][0]["y"]
        else:
            K, V = state[L]
            pk = np.zeros((1, 2, C.CTX - 1, 256), np.float32)
            pv = pk.copy()
            pk[0, :, :pos], pv[0, :, :pos] = K, V
            m = np.full((1, 1, 1, C.CTX), C.MASK_NEG, np.float32)
            m[..., :pos] = 0
            m[..., -1] = 0
            c, s = C.rope_half(pos)
            o = C.Block(f"L{L:02d}").run([dict(x=x[None], cos=c, sin=s, past_k=pk, past_v=pv, mask=m)], "F")[0][0]
            state[L] = (np.concatenate([K, o["k"].reshape(2, 1, 256)], 1), np.concatenate([V, o["v"].reshape(2, 1, 256)], 1))
            x = o["y"]
    return x


def main():
    name = sys.argv[1]
    n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    e = np.load(C.CH / "eval" / f"{name}.npz")
    n0 = int(e["n_prompt"])
    toks = e["tokens"][:n0].tolist()
    t0 = time.time()
    hlast, state = prefill(e["h"][0][:n0])
    print("prefill s", round(time.time() - t0, 1), flush=True)
    gen = []
    for i in range(n_new):
        nxt = int(C.lm_top5(hlast[None])[0, 0])
        gen.append(nxt)
        if nxt in (248044, 248046):  # <|endoftext|>, <|im_end|> (checked by decode later)
            break
        t1 = time.time()
        hlast = step(C.EMB[nxt].astype(np.float32), n0 + i, state)
        print(f"tok {i} id {nxt} step_s {time.time() - t1:.1f}", flush=True)
    ref = e["tokens"][n0:].tolist()
    out = dict(eval=name, n_prompt=n0, dev_gen=gen, ref_gen=ref[:len(gen)],
               exact_prefix=next((i for i, (a, b) in enumerate(zip(gen, ref)) if a != b), min(len(gen), len(ref))))
    (C.CH / f"gen_{C.TAG}_{name}.json").write_text(json.dumps(out))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
