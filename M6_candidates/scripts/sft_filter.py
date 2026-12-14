"""SFT 데이터 3단계: teacher_*.json → NLU 라벨과 응답 유형이 맞는 것만 → work/sft/train.json
제어(control_then_confirm): '처리'류이고 거절이 아니어야 / 조회·판단(query_*): '확인할 수 없'류 / 그 외: 한 문장·80자 이하면 유지"""
import json, re, glob, collections
from pathlib import Path
H = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(H / "scripts"))
from compare import REFUSE, DO  # noqa: E402
rows = sum((json.load(open(f)) for f in sorted(glob.glob(str(H / "work/sft/teacher_*.json")))), [])
keep, why = [], collections.Counter()
for r in rows:
    a = r["answer"]; ref, do = bool(REFUSE.search(a)), bool(DO.search(a[:60]))
    if not a or "\n" in a or len(a) > 80 or r["n_new"] >= 64:
        why["형식"] += 1; continue
    e = r["exec_type"]
    if e == "control_then_confirm" and not (do and not ref):
        why["제어인데 처리 아님"] += 1; continue
    if e.startswith("query") and not ref:
        why["조회인데 지어냄"] += 1; continue
    keep.append(dict(utt=r["utt"], answer=a, fn=r["fn"], exec_type=e))
json.dump(keep, open(H / "work/sft/train.json", "w"), ensure_ascii=False, indent=0)
print("teacher", len(rows), "kept", len(keep), dict(why), collections.Counter(k["exec_type"] for k in keep))
