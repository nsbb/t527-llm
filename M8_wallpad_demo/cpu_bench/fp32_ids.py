"""PC FP32 기준 답: prompts.bin 의 토큰 id 그대로 greedy. usage: python fp32_ids.py <hf dir> <prompts.bin> <out.txt> <count> <max_new> eos...
Kanana 는 cpu_bench/hf_kanana (텍스트 디코더만 Qwen3 형식) 사용."""
import sys, struct, torch
from transformers import AutoModelForCausalLM
hf, pb, outp, cnt, mx = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); eos = set(int(x) for x in sys.argv[6:])
m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float32).eval()
d = open(pb, 'rb').read(); np_ = struct.unpack_from('i', d, 0)[0]; off = 4; out = open(outp, 'w')
for pi in range(min(np_, cnt)):
    n = struct.unpack_from('i', d, off)[0]; ids = list(struct.unpack_from(f'{n}i', d, off + 4)); off += 4 + 4 * n
    x = torch.tensor([ids]); gen = []; past = None
    with torch.no_grad():
        while True:
            o = m(input_ids=x, past_key_values=past, use_cache=True); past = o.past_key_values
            a = int(o.logits[0, -1].argmax()); gen.append(a)
            if a in eos or len(gen) >= mx: break
            x = torch.tensor([[a]])
    out.write(str(pi) + ' ' + ' '.join(map(str, gen)) + '\n'); print(pi, len(gen), flush=True)
