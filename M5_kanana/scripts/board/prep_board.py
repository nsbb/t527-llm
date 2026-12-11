"""Stage files for kanana_runner: nb/*.nb, blocks.txt, host.bin, prompts_*.bin  (run in WSL)"""
import json, os, shutil, struct, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("CHAIN_QT", "L09a=int16,L09m=int16,L12a=int16,L12m=int16,L31a=int16,L31m=int16")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chain_run_k as C  # noqa: E402

OUT = Path(os.environ.get("BOARD_OUT", str(C.M5 / "work/board")))
ATT_ROOT = Path(os.environ.get("BOARD_ATT_ROOT", str(C.CH / "onnx")))
CTX_ = int(os.environ.get("BOARD_CTX", "128"))
PC_ = np.load(os.environ["BOARD_PFX_NPZ"]) if os.environ.get("BOARD_PFX_NPZ") else C.PC
IDS = os.environ.get("BOARD_IDS", str(C.M5 / "work/board/leel_ids.json"))
(OUT / "nb").mkdir(parents=True, exist_ok=True)
ROLE_IN = {"h": 0, "hh": 0, "cos": 1, "sin": 2, "past_k": 3, "past_v": 4, "mask": 5}
lines = []
for L in range(C.NL):
    for k in "am":
        b = C.Block(f"L{L:02d}{k}")
        root = ATT_ROOT if k == "a" else Path(os.environ.get("BOARD_MLP_ROOT", str(C.CH / "onnx")))
        src = root / b.name / f"wksp_{b.qt}_nbg_unify/network_binary.nb"
        b.ins = list(json.load(open(src.parent / "nbg_meta.json"))["Inputs"].values())
        dst = OUT / "nb" / f"{b.nb}.nb"
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy(src, dst)
        ins = [ROLE_IN[m["name"]] for m in b.ins]
        outs = [{"o": 0, "d": 0, "k": 1, "v": 2}[x] for x in b.keys]
        lines.append(f"{b.name} nb/{b.nb}.nb {len(ins)} {' '.join(map(str, ins))} {len(outs)} {' '.join(map(str, outs))}")
if os.environ.get("BOARD_FB"):   # int16 fallback MLPs (runner uses them only when the uint8 MLP clips)
    fbroot = Path(os.environ["BOARD_FB"])
    for L in range(C.NL):
        src = fbroot / f"L{L:02d}m" / "wksp_int16_nbg_unify/network_binary.nb"
        dst = OUT / "nb" / f"L{L:02d}m_int16.nb"
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy(src, dst)
        lines.append(f"L{L:02d}m_fb nb/L{L:02d}m_int16.nb 1 0 1 0")
(OUT / "blocks.txt").write_text("\n".join(lines) + "\n")

PFX = len(PC_["tokens"])
HD, NKV, D, CTX = C.HD, 8, 1280, CTX_
emb = C.EMB.astype(np.float16)
V = emb.shape[0]
hdr = np.zeros(16, np.int32)
hdr[:8] = [0x4B4E4E41, V, D, C.NL, CTX, PFX, HD, NKV]
hdr[8] = np.frombuffer(np.float32(C.EPS).tobytes(), np.int32)[0]
win = np.stack([C.HW[f"L{L}_in"] for L in range(C.NL)]).astype(np.float32)
wpost = np.stack([C.HW[f"L{L}_post"] for L in range(C.NL)]).astype(np.float32)
rc = np.zeros((C.NL, CTX, HD // 2), np.float32); rs = np.zeros_like(rc)
for L in range(C.NL):
    for t in range(CTX):
        c, s = C.rope_half(t, L); rc[L, t], rs[L, t] = c[0], s[0]
pk = np.stack([PC_[f"L{L}_K"] for L in range(C.NL)]).astype(np.float32)
pv = np.stack([PC_[f"L{L}_V"] for L in range(C.NL)]).astype(np.float32)
assert pk.shape == (C.NL, NKV, PFX, HD), pk.shape
with open(OUT / "host.bin", "wb") as f:
    for a in (hdr, C.HW["normw"].astype(np.float32), win, wpost, rc, rs, pk, pv, emb):
        f.write(np.ascontiguousarray(a).tobytes())
pfx = [int(x) for x in PC_["tokens"]]


def write_prompts(name, seqs):
    for s in seqs:
        assert s[:PFX] == pfx, (s[:6], pfx)
        assert len(s) < CTX
    with open(OUT / name, "wb") as f:
        f.write(struct.pack("<i", len(seqs)))
        for s in seqs:
            f.write(struct.pack("<i", len(s))); f.write(np.array(s, np.int32).tobytes())
    print(name, len(seqs), "max len", max(map(len, seqs)))


write_prompts("prompts_leel.bin", json.load(open(IDS)))
if PFX == 3:
  ev = [np.load(C.CH / "eval" / f"e{i}.npz") for i in range(5)]
  write_prompts("prompts_eval.bin", [[int(x) for x in e["tokens"][:int(e["n_prompt"])]] for e in ev])
print("blocks", len(lines), "host.bin", (OUT / "host.bin").stat().st_size, "V", V)
