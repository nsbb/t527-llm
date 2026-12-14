"""속도 측정 전용: HyperCLOVAX-SEED 0.5B 한 층 모양(D1024, FFN4096, GQA16/8, head128, q/k norm 없음)의 ATT/MLP ONNX를
무작위 가중치·무작위 calib로 만든다 (NB 시간은 값이 아니라 모양에 좌우). T=1 → onnx_hcx1, T=4 → onnx_hcx4.
usage (Docker qwen35-env:v1): python3 hcx_time_onnx.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/m5/scripts")
import make_block_onnx as MB, make_split_onnx as MS, make_prefill_onnx as MP  # noqa
D, NQ, NKV, HD, FF, CTX = 1024, 16, 8, 128, 4096, 256
for m in (MB, MS, MP):
    for k, v in dict(D=D, NQ=NQ, NKV=NKV, HD=HD).items():
        if hasattr(m, k):
            setattr(m, k, v)
MB.G.rms = lambda self, x, w, tag: x          # HCX(Llama): q/k RMSNorm 없음
rng = np.random.default_rng(0)
W = lambda o, i: (rng.standard_normal((o, i)) * 0.02).astype(np.float32)  # noqa: E731
P = {"self_attn.q_proj.weight": W(NQ * HD, D), "self_attn.k_proj.weight": W(NKV * HD, D), "self_attn.v_proj.weight": W(NKV * HD, D),
     "self_attn.o_proj.weight": W(D, NQ * HD), "self_attn.q_norm.weight": np.ones(HD, np.float32), "self_attn.k_norm.weight": np.ones(HD, np.float32),
     "mlp.gate_proj.weight": W(FF, D), "mlp.up_proj.weight": W(FF, D), "mlp.down_proj.weight": W(D, FF)}
for T in (1, 4):
    root = Path(f"/m5/work/chain/onnx_hcx{T}")
    if T == 1:
        att, mlp = MS.build_att(P, CTX), MS.build_mlp(P)
        shp = dict(h=[1, D], cos=[1, HD // 2], sin=[1, HD // 2], past_k=[1, NKV, CTX - 1, HD], past_v=[1, NKV, CTX - 1, HD], mask=[1, 1, 1, CTX]); hh = [1, D]
    else:
        att, mlp = MP.build_att_T(P, CTX, T), MP.build_mlp_T(P, T)
        shp = dict(h=[1, T, D], cos=[1, T, 1, HD // 2], sin=[1, T, 1, HD // 2], past_k=[1, NKV, CTX - T, HD], past_v=[1, NKV, CTX - T, HD], mask=[1, 1, T, CTX]); hh = [1, T, D]
    da, dm = root / "L00a", root / "L00m"
    MS.save(*att, da, f"hcx_att_T{T}"); MS.save(*mlp, dm, f"hcx_mlp_T{T}")
    for d in (da, dm):
        (d / "calib").mkdir(exist_ok=True)
    la, lm = [], []
    for s in range(20):
        for k, sh in shp.items():
            x = rng.standard_normal(sh).astype(np.float32)
            if k == "mask":
                x = np.where(rng.random(sh) < 0.5, 0, -30).astype(np.float32)
            np.save(da / "calib" / f"s{s:02d}_{k}.npy", x)
        np.save(dm / "calib" / f"s{s:02d}_hh.npy", rng.standard_normal(hh).astype(np.float32))
        la.append(" ".join(f"{da}/calib/s{s:02d}_{k}.npy" for k in shp)); lm.append(f"{dm}/calib/s{s:02d}_hh.npy")
    (da / "calib/dataset_abs.txt").write_text("\n".join(la) + "\n"); (dm / "calib/dataset_abs.txt").write_text("\n".join(lm) + "\n")
    print("ok T", T)
