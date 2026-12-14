"""SFT 데이터 1단계: NLU 학습 발화 → 르엘 220 근접 중복 제거 → fn별 층화 샘플.
usage: python3 sft_data.py N  -> work/sft/utts.json  (르엘은 평가 전용: 정규화 완전일치 + 문자 bigram 자카드 >= 0.5 제거)"""
import json, random, re, sys
from collections import defaultdict
from pathlib import Path
H = Path(__file__).resolve().parents[1]; T = H.parents[1]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
norm = lambda s: re.sub(r"[^가-힣a-zA-Z0-9]", "", s)  # noqa: E731
bg = lambda s: {s[i:i + 2] for i in range(len(s) - 1)} or {s}  # noqa: E731
leel = [norm(r["utt"]) for r in json.load(open(H.parent / "M5_kanana/results/leel/rows.json"))]
for r in json.load(open(H.parent / "M5_kanana/results/leel/rows.json")):   # '현관문/현관/도어락 열어줘' 같은 슬래시 묶음도 개별 발화로
    leel += [norm(x) for x in r["utt"].split("/")]
LB = [bg(x) for x in leel]
src = json.load(open(T / "t527-nlu/data/train/train_final_v13.json"))
src += [dict(utterance=json.loads(l)["utterance"], labels=json.loads(l)["labels"]) for l in open(T / "t527-nlu/nlu_training_data.jsonl")]
seen, keep, drop = set(), defaultdict(list), 0
for r in src:
    u = r["utterance"].strip(); n = norm(u)
    if not n or n in seen:
        continue
    seen.add(n); b = bg(n)
    if n in leel or any(len(b & x) / len(b | x) >= 0.5 for x in LB):
        drop += 1; continue
    keep[r["labels"]["fn"]].append(dict(utt=u, fn=r["labels"]["fn"], exec_type=r["labels"]["exec_type"]))
random.seed(0)
per = N // len(keep); out = []
for fn, v in keep.items():
    random.shuffle(v); out += v[:per]
random.shuffle(out)
json.dump(out, open(H / "work/sft/utts.json", "w"), ensure_ascii=False, indent=0)
print("source", len(src), "unique", len(seen), "dropped(leel-near)", drop, "kept", sum(map(len, keep.values())), "sampled", len(out), "fns", len(keep))
