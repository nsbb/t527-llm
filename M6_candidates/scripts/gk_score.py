"""일반상식 97문항 채점: 키워드('|' 하나라도, '&' 모두) 포함 + 거부('확인할 수 없' 등) + 잘림.
chat 범주는 키워드 대신: 거부하지 않고 잘리지 않으면 OK (자연스러움은 따로 읽어서 판단).
usage: python3 gk_score.py tag1=results/a.json tag2=... -> 표"""
import json, re, sys
from pathlib import Path
H = Path(__file__).resolve().parents[1]
REFUSE = re.compile(r"(확인할 수 없|확인이 어렵|알 수 없|제공할 수 없|답변.{0,4}어렵|지원하지 않|모르겠)")
G = {r["no"]: r for r in json.load(open(H / "work/gk/gk_eval.json"))}


def hit(key, a):
    if "&" in key:
        return all(k in a for k in key.split("&"))
    return any(k in a for k in key.split("|"))


def score(res):
    by = {}
    for x in res:
        g = G[x["no"]]; a = x["answer"]; ref = bool(REFUSE.search(a))
        ok = (not ref and not x.get("truncated")) if g["key"] == "@chat" else hit(g["key"], a)
        d = by.setdefault(g["cat"], [0, 0, 0]); d[0] += ok; d[1] += 1; d[2] += ref
    return by


if __name__ == "__main__":
    cats = ["hist", "geo", "sci", "math", "lang", "life", "quiz", "chat"]
    print("| 모델 | " + " | ".join(cats) + " | 상식 합계(87) | 거부 | 평균 길이 |")
    print("|" + "---|" * (len(cats) + 4))
    for arg in sys.argv[1:]:
        tag, p = arg.split("=", 1); res = json.load(open(p)); by = score(res)
        kn = sum(by[c][0] for c in cats if c != "chat"); kt = sum(by[c][1] for c in cats if c != "chat")
        print(f"| {tag} | " + " | ".join(f"{by[c][0]}/{by[c][1]}" for c in cats) +
              f" | **{kn}/{kt} ({100*kn/kt:.0f}%)** | {sum(v[2] for v in by.values())} | {sum(len(x['answer']) for x in res)/len(res):.0f}자 |")
