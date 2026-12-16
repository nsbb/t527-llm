"""모델별 대화 템플릿 chat.json — 앱은 head + (user_pre + 발화 + user_post + [답 + asst_end])* 로 프롬프트를 만든다.
보드 측정에 쓴 prompts_leel.bin 첫 프롬프트와 토큰이 완전히 같은지 검증한다.
usage: python3 make_chat_json.py <name> <board_dir> <tok_dir> <kind>"""
import json, struct, sys
sys.path.insert(0, "/m5/scripts/board")
from transformers import AutoTokenizer
name, bd, td, kind = sys.argv[1:5]
P = {"plain": dict(head="", user_pre="<|im_start|>user\n", user_post="<|im_end|>\n<|im_start|>assistant\n", asst_end="<|im_end|>\n"),
     "qwen_default": dict(head="<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n",
                          user_pre="<|im_start|>user\n", user_post="<|im_end|>\n<|im_start|>assistant\n", asst_end="<|im_end|>\n")}
if kind in ("kanana_sys2", "kanana_nosys"):
    from sysprompt import SYS2
    tok = AutoTokenizer.from_pretrained(td, trust_remote_code=True)
    U1, A1, U2 = "XUSERONEX", "XASSTONEX", "XUSERTWOX"
    sysm = [{"role": "system", "content": SYS2}] if kind == "kanana_sys2" else []
    full = tok.apply_chat_template(sysm + [{"role": "user", "content": U1}, {"role": "assistant", "content": A1}, {"role": "user", "content": U2}], tokenize=False, add_generation_prompt=True)
    head_up = full[:full.index(U1)]; mid1 = full[full.index(U1) + len(U1):full.index(A1)]; mid2 = full[full.index(A1) + len(A1):full.index(U2)]
    tail = full[full.index(U2) + len(U2):]
    # user_pre = mid2의 끝부분과 head_up의 끝부분 공통
    k = 0
    while k < min(len(head_up), len(mid2)) and head_up[-1 - k] == mid2[-1 - k]:
        k += 1
    up = head_up[len(head_up) - k:]
    spec = dict(head=head_up[:len(head_up) - k], user_pre=up, user_post=tail, hist_user_post=mid1, asst_end=mid2[:len(mid2) - k])   # 생성 차례만 <think></think> 붙음
else:
    tok = AutoTokenizer.from_pretrained(td, trust_remote_code=True)
    spec = P[kind]
b = open(f"{bd}/prompts_leel.bin", "rb").read(); n0 = struct.unpack_from("<i", b, 4)[0]; ids0 = list(struct.unpack_from(f"<{n0}i", b, 8))
rows = json.load(open("/m5/results/leel/rows.json"))
mine = tok(spec["head"] + spec["user_pre"] + rows[0]["utt"] + spec["user_post"], add_special_tokens=False).input_ids
meta = json.load(open(f"{bd}/meta.json")) if __import__("os").path.exists(f"{bd}/meta.json") else {}
spec.update(name=name, kind=kind, ctx=meta.get("CTX"), pfx=meta.get("PFX"))
print(name, "board prompt0 == chat.json prompt0:", mine == ids0, len(mine), len(ids0))
if mine != ids0:
    print(" board:", tok.decode(ids0)[:300]); print(" mine :", tok.decode(mine)[:300]); sys.exit(1)
json.dump(spec, open(f"/m7/work/chat/{name}.json", "w"), ensure_ascii=False, indent=1)
