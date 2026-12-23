"""데브킷 KVQ 출력(qi id...) vs FP32 정답(vq_ref.json): 디코드 + 토큰 일치 + 표. usage: python compare_board.py MODEL_DIR REF_JSON BOARD_OUT BOARD_LOG OUT.md"""
import sys, json, re
from transformers import AutoTokenizer
MD, REF, OUTF, LOG, MD_OUT = sys.argv[1:6]
tok = AutoTokenizer.from_pretrained(MD)
ref = json.load(open(REF)); items = ref["items"]
board = {}
for l in open(OUTF):
    p = l.split()
    if p: board[int(p[0])] = [int(x) for x in p[1:] if int(x) not in (128010, 128001)]
logs = [l for l in open(LOG) if l.startswith("[")]
rows, same = [], 0
for i, it in enumerate(items):
    b = board.get(i, []); r = [x for x in it["ans_ids"] if x not in (128010, 128001)]
    k = 0
    while k < min(len(b), len(r)) and b[k] == r[k]: k += 1
    full = b == r; same += full
    rows.append((it["img"], it["q"], tok.decode(r, skip_special_tokens=True), tok.decode(b, skip_special_tokens=True), f"{k}/{len(r)}" + (" ✓" if full else ""), logs[i].strip() if i < len(logs) else ""))
with open(MD_OUT, "w") as f:
    f.write(f"# 데브킷(T527) Kanana pf4_nosys + 이미지 {ref['res']}px vs PC FP32\n\n- 이미지 인코더: PC FP32 출력 주입 (중간 단계), LLM: T527 NPU (ATT uint8 / MLP int16, CTX {ref['ctx']})\n- 시스템 문구: {ref['sys']}\n- 답 전체 일치 {same}/{len(items)}\n\n")
    f.write("| 사진 | 질문 | PC FP32 | T527 NPU | 앞부분 일치 토큰 |\n|---|---|---|---|---|\n")
    for r in rows: f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |\n")
    f.write("\n## 보드 로그\n```\n" + "".join(logs) + "```\n")
print(f"same {same}/{len(items)}")
for r in rows: print(r[0], r[1], "|PC|", r[2][:70], "|NPU|", r[3][:70], "|", r[4])
