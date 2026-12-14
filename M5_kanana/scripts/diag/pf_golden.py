"""ORT fp32 golden for prefill test: onnx_pf16 L05a/L05m calib s000..s003 and onnx_c2 L05a/L05m calib s00..s03"""
import numpy as np, onnxruntime as ort
from pathlib import Path
for root, pat in (("/m5/work/chain/onnx_pf16", "s{:03d}"), ("/m5/work/chain/onnx_c2", "s{:02d}")):
    for b, names, outs in (("L05a", ["h", "cos", "sin", "past_k", "past_v", "mask"], ["o"]), ("L05m", ["hh"], ["d"])):
        d = Path(root) / b
        s = ort.InferenceSession(str(d / "block.onnx"), providers=["CPUExecutionProvider"])
        for i in range(4):
            f = {n: np.load(d / "calib" / f"{pat.format(i)}_{n}.npy") for n in names}
            np.save(d / "calib" / f"{pat.format(i)}_ort_{outs[0]}.npy", s.run(outs, f)[0])
        print(root, b, "ok")
