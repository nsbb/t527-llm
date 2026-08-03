#!/usr/bin/env python3
"""Measure device-vs-ORT bias for SmolLM2-360M."""
import argparse, json, subprocess
from pathlib import Path
import numpy as np
import onnxruntime as ort

ADB = "/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib-dir", required=True, type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=960)
    ap.add_argument("--dev-dir", default="/data/local/tmp/smollm2_360m_llm")
    ap.add_argument("--out-prefix", default="device_bias_360m")
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    q = list(meta["Outputs"].values())[0]["quantize"]
    scale, zp = q["scale"], q["zero_point"]

    calibs = sorted(args.calib_dir.glob("calib_*.npy"))[:args.n]
    print(f"using {len(calibs)} calibs")
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    ort_all = np.zeros((len(calibs), args.seq_len, args.hidden), dtype=np.float32)
    dev_all = np.zeros_like(ort_all)
    for i, cf in enumerate(calibs):
        tokens = np.load(cf).astype(np.int32).reshape(1, args.seq_len)
        ort_all[i] = sess.run(["final_rms_out"], {"token_ids": tokens})[0][0]
        tokens.tofile("/tmp/input_0.dat")
        subprocess.run([ADB, "push", "/tmp/input_0.dat", f"{args.dev_dir}/input_0.dat"], check=True, capture_output=True)
        subprocess.run([ADB, "shell", f"cd {args.dev_dir} && LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/vpm_run_aarch64 -s sample.txt -l 1 -b 0"], check=True, capture_output=True)
        subprocess.run([ADB, "pull", f"{args.dev_dir}/output_0.dat", "/tmp/output_0.dat"], check=True, capture_output=True)
        raw = np.fromfile("/tmp/output_0.dat", dtype=np.uint8)
        dev_all[i] = ((raw.astype(np.int32) - zp).astype(np.float32) * scale).reshape(args.seq_len, args.hidden)
        if (i+1) % 20 == 0: print(f"  {i+1}/{len(calibs)}")

    diff = dev_all - ort_all
    np.save(f"{args.out_prefix}_all.npy", diff.mean(axis=(0,1)))
    np.save(f"{args.out_prefix}_content.npy", diff[:,24:32,:].mean(axis=(0,1)))
    print(f"content |max|={np.abs(diff[:,24:32,:].mean(axis=(0,1))).max():.3f}")


if __name__ == "__main__":
    main()
