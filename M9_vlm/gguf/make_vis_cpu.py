"""CPU용 이미지 인코더 ONNX: clean export(GQA native) FP32 → MatMulNBits int8(32개마다 눈금, int8 계산) + 사진 6장 입력/정답 비교.
usage (docker qwen35-env:gpu, onnx_ir 필요): python make_vis_cpu.py MODEL_DIR IMG_DIR VQ_BIN OUT_DIR
OUT_DIR: vis_fp32.onnx, vis_q8.onnx(.data), pv/home{k}.f32 (기기 입력), emb_{fp32,q8}/home{k}.f32 (출력)"""
import sys, os, struct, subprocess, numpy as np, onnxruntime as ort
from PIL import Image
from transformers import AutoProcessor
MD, ID, VQ, OUT = sys.argv[1:5]; R = 224; H = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
fp = f"{OUT}/vis_fp32.onnx"; q8 = f"{OUT}/vis_q8.onnx"
if not os.path.exists(fp):
    subprocess.check_call([sys.executable, f"{H}/../scripts/export_vision_clean.py", MD, fp], env=dict(os.environ, RES=str(R), GQA="native", NORM="rms"))
if not os.path.exists(q8):
    subprocess.check_call([sys.executable, f"{H}/../../M8_wallpad_demo/onnx_full/quant_nbits.py", fp, q8, "8", "4"])
# vq.bin 에서 사진별(질문 3개씩) 원본 이미지 임베딩
d = open(VQ, "rb").read(); nq = struct.unpack_from("i", d, 0)[0]; o = 4; ref = []
for i in range(nq):
    n, ni, D = struct.unpack_from("3i", d, o); o += 12 + 4 * n + 12 * n
    e = np.frombuffer(d, np.float32, ni * D, o).reshape(ni, D); o += 4 * ni * D
    if i % 3 == 0: ref.append(e)
proc = AutoProcessor.from_pretrained(MD, trust_remote_code=True); ip = proc.image_processor; ip.size = {"shortest_edge": R * R, "longest_edge": R * R}
for k in ("min_pixels", "max_pixels"):
    if hasattr(ip, k): setattr(ip, k, R * R)
so = ort.SessionOptions(); so.intra_op_num_threads = 8
S = {t: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for t, p in (("fp32", fp), ("q8", q8))}
for t in S: os.makedirs(f"{OUT}/emb_{t}", exist_ok=True)
os.makedirs(f"{OUT}/pv", exist_ok=True)
cs = lambda a, b: float((a.ravel() @ b.ravel()) / np.linalg.norm(a) / np.linalg.norm(b))
for k in range(1, 7):
    img = Image.open(f"{ID}/home{k}.jpg").convert("RGB").resize((R, R), Image.BICUBIC)
    pv = ip(images=[img], return_tensors="np")["pixel_values"].astype(np.float32)[None]
    pv.tofile(f"{OUT}/pv/home{k}.f32")
    line = [f"home{k} pv{list(pv.shape)}"]
    for t, s in S.items():
        y = s.run(None, {"pixel_values": pv})[0][0]; y.astype(np.float32).tofile(f"{OUT}/emb_{t}/home{k}.f32")
        line.append(f"{t} cos {cs(y, ref[k-1]):.5f}")
    print(" | ".join(line), flush=True)
for p in (fp, q8): print(p, sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.startswith(os.path.basename(p))) // 2**20, "MB")
