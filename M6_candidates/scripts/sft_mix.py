"""SFT v6 데이터 조립: 월패드 응답(train.json, 포괄 거부문 제거) + 숫자 템플릿 300(train_digits.json)
+ 일반 질문 리플레이(HCX 원본 자기 증류, 앞 2문장, 미완성·목록형 제외) + 산수(코드로 계산한 정답).
usage: python3 sft_mix.py -> work/sft/v6_extra.json (train.json은 sft_hcx.py가 기본으로 읽으므로 여기선 제외 목록만 반영해 v6_base.json을 따로 만든다)"""
import json, re
from pathlib import Path
H = Path(__file__).resolve().parents[1] / "work"
base = [x for x in json.load(open(H / "sft/train.json")) if "뉴스, 주가" not in x["answer"] and "현재 시각과 날씨" not in x["answer"]]
rep = []
for f in ["gk/replay_hcxorig.json", "gk/replay2_a.json", "gk/replay2_b.json"]:
    for x in json.load(open(H / f)):
        a = x["answer"].split("\n")[0].replace("**", "").strip()
        s = re.findall(r"[^.!?]*[.!?]", a)[:2]; a = "".join(s).strip()
        if len(a) < 8 or re.search(r"[:：]|다음과 같|다음은|몇 가지", a) or x["utt"].rstrip("?") in a[:len(x["utt"])]:
            continue
        rep.append(dict(utt=x["utt"], answer=a))
ar = json.load(open(H / "sft/arith.json"))
json.dump(base, open(H / "sft/v6_base.json", "w"), ensure_ascii=False, indent=0)
json.dump(rep + ar, open(H / "sft/v6_extra.json", "w"), ensure_ascii=False, indent=0)
print("base", len(base), "replay", len(rep), "arith", len(ar))
