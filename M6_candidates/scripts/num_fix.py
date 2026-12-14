"""호스트 후처리: 답 속 숫자를 발화 속 숫자로 순서대로 되돌린다 (개수가 같을 때만). 0.5B 모델이 숫자를 잘못 옮기는 문제용.
usage: python3 num_fix.py results/X.json  -> 바뀐 문장 수 출력, results/X_numfix.json 저장"""
import json, re, sys
NUM = re.compile(r"\d+")


def fix(utt, ans):
    u = NUM.findall(utt); a = NUM.findall(ans)
    if not u or len(u) != len(a) or u == a or re.search(r"0{3,}", utt):   # 익명화된 000000 류는 건드리지 않음
        return ans
    it = iter(u)
    return NUM.sub(lambda m: next(it), ans)


if __name__ == "__main__":
    d = json.load(open(sys.argv[1])); n = 0
    for r in d:
        f = fix(r["utt"], r["answer"])
        if f != r["answer"]:
            n += 1; print(r["utt"][:40], "|", r["answer"][:50], "->", f[:50]); r["answer"] = f
    json.dump(d, open(sys.argv[1].replace(".json", "_numfix.json"), "w"), ensure_ascii=False, indent=1)
    print("changed", n)
