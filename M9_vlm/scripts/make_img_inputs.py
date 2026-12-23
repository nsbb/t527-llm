"""데브킷 검증용 입력: 사진별 [프롬프트 id, mRoPE 위치(3축), FP32 이미지 임베딩] + HF FP32 greedy 정답.
이미지 인코더는 여기서는 PC FP32 (LLM 부분만 보드에서 검증하는 중간 단계).
usage (docker qwen35-env:gpu): RES=256 SYS=1 python make_img_inputs.py MODEL_DIR IMG_DIR OUT_DIR
out: OUT_DIR/vq.bin = int32 nq, 각 질문마다 int32 [n, nimg, D] + ids[n] + pos[3n] + float32 emb[nimg*D]
     OUT_DIR/vq_ref.json = 질문·FP32 답 id/텍스트"""
import sys, os, json, struct, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
MD, ID, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
R = int(os.environ.get("RES", "256")); CTX = int(os.environ.get("CTX", "128"))
SYS = "당신은 집 안 사진을 보고 답하는 월패드 비서입니다. 항상 존댓말로 짧게 답하세요." if os.environ.get("SYS") == "1" else os.environ.get("SYS") or None
SUF = os.environ.get("USUF", "")   # 질문 뒤에 붙이는 지시문 (보드 PFX = <|im_start|>user\n 이라 시스템 문구 대신 사용)
Q = json.load(open(os.path.join(os.path.dirname(__file__), "questions.json")))
proc = AutoProcessor.from_pretrained(MD, trust_remote_code=True)
ip = proc.image_processor; ip.size = {"shortest_edge": R * R, "longest_edge": R * R}
for k in ("min_pixels", "max_pixels"):
    if hasattr(ip, k): setattr(ip, k, R * R)
model = AutoModelForImageTextToText.from_pretrained(MD, trust_remote_code=True, dtype=torch.float32).to("cuda").eval()
EOS = (128010, 128001)
blob, ref = [], []
with torch.no_grad():
    for name, qs in Q.items():
        img = Image.open(f"{ID}/{name}").convert("RGB").resize((R, R), Image.BICUBIC)
        for q in qs:
            msgs = ([{"role": "system", "content": SYS}] if SYS else []) + [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUF}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
            ids = inp["input_ids"]; n = ids.shape[1]
            if not SYS: assert ids[0, :3].tolist() == [128009, 3043, 198], ids[0, :3]
            pos, _ = model.model.get_rope_index(ids, inp["image_grid_thw"], inp["attention_mask"])
            emb = model.model.get_image_features(inp["pixel_values"], inp["image_grid_thw"])
            emb = emb[0] if isinstance(emb, (tuple, list)) else emb
            emb = emb.float().cpu().numpy(); nimg = emb.shape[0]
            # FP32 greedy (CTX 한도 안에서, 보드와 같은 최대 64토큰)
            model.model.rope_deltas = None
            out = model(**inp, use_cache=True, logits_to_keep=1); pkv, L, new = out.past_key_values, n, []
            while L < CTX - 1 and len(new) < 64:
                nx = int(out.logits[0, -1].argmax()); new.append(nx)
                if nx in EOS: break
                out = model(input_ids=torch.tensor([[nx]], device="cuda"), attention_mask=torch.ones(1, L + 1, dtype=torch.long, device="cuda"), past_key_values=pkv, use_cache=True, logits_to_keep=1)
                pkv, L = out.past_key_values, L + 1
            tok_emb = model.model.get_input_embeddings().weight
            print(f"{name} n={n} nimg={nimg} pos_max={int(pos.max())} |img emb| rms={np.sqrt((emb**2).mean()):.4f} max={np.abs(emb).max():.3f} | text emb rms={tok_emb.float().pow(2).mean().sqrt():.4f} | {q} -> {proc.tokenizer.decode(new, skip_special_tokens=True)}", flush=True)
            b = struct.pack("3i", n, nimg, emb.shape[1]) + ids[0].cpu().numpy().astype(np.int32).tobytes() + pos[:, 0, :].cpu().numpy().astype(np.int32).tobytes() + emb.astype(np.float32).tobytes()
            blob.append(b)
            ref.append(dict(img=name, q=q, n=n, nimg=nimg, ids=ids[0].tolist(), ans_ids=new, ans=proc.tokenizer.decode(new, skip_special_tokens=True)))
open(f"{OUT}/vq.bin", "wb").write(struct.pack("i", len(blob)) + b"".join(blob))
json.dump(dict(res=R, sys=SYS or ("질문 뒤 지시문: " + SUF.strip() if SUF else None), ctx=CTX, items=ref), open(f"{OUT}/vq_ref.json", "w"), ensure_ascii=False, indent=1)
print("text:", repr(text))
