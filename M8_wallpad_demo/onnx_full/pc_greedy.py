"""PC 확인: prompts.bin 토큰 그대로 greedy → kanana_runner 와 같은 출력 형식. usage: python pc_greedy.py <model.onnx> <prompts.bin> <out.txt> <count> <max_new> eos..."""
import sys, struct, time, numpy as np, onnxruntime as ort
mp, pb, outp, cnt, mx = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); eos = set(int(x) for x in sys.argv[6:])
so = ort.SessionOptions(); so.intra_op_num_threads = 8
s = ort.InferenceSession(mp, so, providers=["CPUExecutionProvider"])
shp = s.get_inputs()[1].shape; L, KVH, HD = shp[0], shp[1], shp[3]
d = open(pb, "rb").read(); n_ = struct.unpack_from("i", d, 0)[0]; off = 4; out = open(outp, "w")
for pi in range(min(n_, cnt)):
    n = struct.unpack_from("i", d, off)[0]; ids = list(struct.unpack_from(f"{n}i", d, off + 4)); off += 4 + 4 * n
    pk = pv = np.zeros((L, KVH, 0, HD), np.float32); x = np.array([ids], np.int64); gen = []; t0 = time.time()
    while True:
        lg, pk, pv = s.run(None, {"input_ids": x, "past_k": pk, "past_v": pv})
        a = int(lg[0].argmax()); gen.append(a)
        if a in eos or len(gen) >= mx: break
        x = np.array([[a]], np.int64)
    out.write(f"{pi} " + " ".join(map(str, gen)) + "\n"); out.flush(); print(pi, len(gen), f"{time.time()-t0:.1f}s", flush=True)
