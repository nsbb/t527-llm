"""캘리브레이션 v2: 10문장x2위치(20샘플) -> 48문장x6위치(288샘플).
르엘 테스트 문장은 쓰지 않는다(테스트셋 누수 방지). 절반은 시스템 프롬프트 v2를 붙여 긴 문맥(ctx256)도 포함.
FP32 greedy 40토큰 생성 후, 응답 구간에서 고르게 6개 위치의 decode-step 입력을 기록 -> /m5/work/chain/calib2/LNN_steps.npy"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/m5/scripts"); sys.path.insert(0, "/m5/scripts/board")
import kref as R, kgen  # noqa
from sysprompt import SYS2  # noqa
from transformers import AutoModelForCausalLM, AutoTokenizer
P = ["오늘 저녁 메뉴 추천해줘", "서울에서 부산까지 KTX로 얼마나 걸려?", "감기 걸렸을 때 좋은 음식 알려줘", "파이썬에서 리스트 정렬하는 법",
     "비 오는 날 아이랑 집에서 할 놀이", "운동을 꾸준히 하는 팁 알려줘", "1부터 10까지 더하면 얼마야?", "봄에 가볼 만한 국내 여행지",
     "회의록 요약하는 방법", "고양이가 밥을 안 먹어요", "잠이 안 올 때 어떻게 해?", "환율이 오르면 뭐가 좋아?",
     "엘리베이터가 자주 고장 나는데 어디에 연락해?", "분리수거 요일이 언제야?", "택배가 경비실에 와 있대", "층간소음 때문에 힘들어",
     "작은방 보일러 온도 좀 올려줘", "안방 조명 밝기 낮춰줘", "현관 도어락 잠겼는지 봐줘", "가스 밸브 잠가줘",
     "환기 시스템 강하게 틀어줘", "거실 커튼 반만 닫아줘", "내일 아침 7시에 깨워줘", "관리비 이번 달 얼마 나왔어?",
     "주차장에 내 차 어디 있어?", "방문 차량 등록해줘", "오늘 미세먼지 어때?", "주말 날씨 알려줘",
     "커뮤니티 헬스장 몇 시까지 해?", "독서실 자리 예약하고 싶어", "엄마한테 전화 걸어줘", "음악 틀어줘",
     "에어컨 제습 모드로 바꿔줘", "아이방 난방 꺼줘", "모든 불 다 꺼줘", "외출 모드로 바꿔줘",
     "전기 사용량이 지난달보다 많아?", "물 사용량 알려줘", "공지사항 새로 올라온 거 있어?", "놀이터 공사 언제 끝나?",
     "너는 무슨 일을 할 수 있어?", "고마워", "심심해", "재미있는 이야기 해줘", "영어로 안녕하세요가 뭐야?",
     "오늘 무슨 요일이야?", "라면 맛있게 끓이는 법", "강아지 산책은 하루에 몇 번 해야 해?"]
N_NEW, NPOS = 40, 6
tok = AutoTokenizer.from_pretrained(R.MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(R.MODEL, dtype=torch.float32, trust_remote_code=True).eval()
torch.set_num_threads(16)
seqs, recs = [], []
for i, p in enumerate(P):
    msgs = ([{"role": "system", "content": SYS2}] if i % 2 else []) + [{"role": "user", "content": p}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).input_ids
    new = kgen.generate(model, ids, N_NEW, eos=(128010, 128001))
    s = ids[0].tolist() + list(new); n0 = ids.shape[1]
    pos = sorted(set(np.linspace(n0 - 1, len(s) - 1, NPOS).round().astype(int).tolist()))
    seqs.append(np.array(s)); recs.append(tuple(pos))
    print(i, len(s), pos, repr(tok.decode(new)[:50]), flush=True)
del model
emb = R.W("model.language_model.embed_tokens.weight")
out = Path("/m5/work/chain/calib2"); out.mkdir(parents=True, exist_ok=True)
h = [emb[s] for s in seqs]
for L in range(R.NL):
    p = R.load_layer(L); steps = []
    for i in range(len(seqs)):
        h[i], st = R.run_layer(L, p, h[i], rec_pos=recs[i]); steps += st
    np.save(out / f"L{L:02d}_steps.npy", np.array(steps, dtype=object), allow_pickle=True)
    print("layer", L, len(steps), flush=True)
