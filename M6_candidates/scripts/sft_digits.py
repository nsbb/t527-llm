"""숫자 보강 데이터: 시간·온도·분·층·퍼센트가 든 제어 명령을 템플릿으로 생성 (SFT v1/v2가 숫자를 못 옮기는 문제).
르엘 220과 문자 bigram 자카드 >= 0.5인 문장은 제외 (sft_data.py와 같은 기준). usage: python3 sft_digits.py N -> work/sft/train_digits.json"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
R = Path(__file__).resolve().parents[1]; random.seed(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
leel = [r["utt"] for r in json.load(open(R.parent / "M5_kanana/results/leel/rows.json"))]
def bg(s): s = s.replace(" ", ""); return {s[i:i + 2] for i in range(len(s) - 1)}
LB = [bg(u) for u in leel]
def near(u): b = bg(u); return any(len(b & x) / max(1, len(b | x)) >= 0.5 for x in LB)
ROOM = ["거실", "안방", "작은방", "아이방", "주방", "서재", "침실"]
DEV = [("조명", "을", "켜", "꺼"), ("에어컨", "을", "켜", "꺼"), ("난방", "을", "켜", "꺼"), ("환기", "를", "켜", "꺼"), ("전동커튼", "을", "열어", "닫아"), ("보일러", "를", "켜", "꺼"), ("공기청정기", "를", "켜", "꺼")]
def ampm(h): return ("오전" if h < 12 else "오후") + f" {h if h <= 12 else h - 12}시"
def gen():
    room = random.choice(ROOM); dev, j, von, voff = random.choice(DEV)
    act = act2 = von if random.random() < .5 else voff
    k = random.randrange(8)
    if k == 0:
        h = random.randint(5, 23); t = ampm(h); return f"{t}에 {room} {dev} {act}줘", f"{t}에 {room} {dev}{j} {act2}드리도록 예약했습니다."
    if k == 1:
        m = random.choice([5, 10, 15, 20, 30, 40, 50, 90]); return f"{m}분 뒤에 {room} {dev} {act}줘", f"{m}분 뒤에 {room} {dev}{j} {act2}드리겠습니다."
    if k == 2:
        c = random.randint(18, 28); d = random.choice(["에어컨", "난방", "보일러"]); return f"{room} {d} {c}도로 맞춰줘", f"{room} {d} 온도를 {c}도로 설정해 드렸습니다."
    if k == 3:
        h1 = random.randint(6, 11); h2 = random.randint(13, 22); return f"{ampm(h1)}부터 {ampm(h2)}까지 {room} {dev} {act}줘", f"{ampm(h1)}부터 {ampm(h2)}까지 {room} {dev}{j} {act2} 두도록 예약했습니다."
    if k == 4:
        h = random.randint(1, 8); return f"{h}시간 동안만 {room} {dev} {act}줘", f"{room} {dev}{j} {h}시간 동안 {act2} 두겠습니다."
    if k == 5:
        p = random.choice([10, 20, 30, 40, 50, 60, 70, 80]); return f"{room} 조명 밝기 {p}퍼센트로 해줘", f"{room} 조명 밝기를 {p}퍼센트로 조절해 드렸습니다."
    if k == 6:
        h = random.randint(5, 23); m = random.choice([10, 20, 30, 40, 50]); t = f"{ampm(h)} {m}분"; return f"매일 {t}에 {room} {dev} {act}줘", f"매일 {t}에 {room} {dev}{j} {act2}드리도록 예약했습니다."
    s = random.choice([10, 20, 30, 40, 50, 60]); return f"외출 설정 대기 시간을 {s}초로 바꿔줘", f"외출 설정 대기 시간을 {s}초로 변경해 드렸습니다."
out, seen = [], set()
while len(out) < N:
    u, a = gen()
    if u in seen or near(u): continue
    seen.add(u); out.append(dict(utt=u, answer=a, fn="digits_aug", exec_type="control_then_confirm"))
json.dump(out, open(R / "work/sft/train_digits.json", "w"), ensure_ascii=False, indent=0)
print(len(out), out[:3])
