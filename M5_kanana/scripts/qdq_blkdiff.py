# 블록 하나: FP32 block.onnx vs QDQ onnx 텐서별 cos. usage: python qdq_blkdiff.py <fp32.onnx> <qdq.onnx> <KORT_DUMP 로 저장한 입력 접두어>
import sys, numpy as np, onnx, onnxruntime as ort
fp, qd, dump = sys.argv[1:4]
def expose(p):
    m = onnx.load(p); have = {o.name for o in m.graph.output}
    names = []
    for n in m.graph.node:
        for o in n.output:
            if o and o not in have: m.graph.output.append(onnx.ValueInfoProto(name=o)); names.append(o)
    return m, [n for n in m.graph.node]
mf, nf = expose(fp); mq, nq = expose(qd)
sf = ort.InferenceSession(mf.SerializeToString(), providers=['CPUExecutionProvider'])
sq = ort.InferenceSession(mq.SerializeToString(), providers=['CPUExecutionProvider'])
feeds = {}
for i, x in enumerate(sf.get_inputs()):
    a = np.fromfile(f"{dump}.in{i}.f32", np.float32); feeds[x.name] = a.reshape([d if isinstance(d,int) else -1 for d in x.shape])
of = dict(zip([o.name for o in sf.get_outputs()], sf.run(None, feeds)))
oq = dict(zip([o.name for o in sq.get_outputs()], sq.run(None, feeds)))
for n in nf:
    for o in n.output:
        if o in oq and o in of:
            a = of[o].astype(np.float64).ravel(); b = oq[o].astype(np.float64).ravel()
            if a.size != b.size or a.size == 0: continue
            c = (a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
            flag = ' <<<' if c < 0.99 else ''
            print(f"{n.op_type:12s} {o[:60]:60s} cos {c:.4f} fp[{a.min():.3g},{a.max():.3g}] q[{b.min():.3g},{b.max():.3g}]{flag}")
