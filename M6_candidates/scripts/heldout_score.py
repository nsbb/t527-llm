"""새 시험셋(르엘·SFT 학습·NLU 학습과 글자쌍 유사도 < 0.6, 156문장) 채점 — 말투 + 내용.
- ctrl(75): 처리형 답 + 기기 이름 유지 + 발화 숫자 그대로 → 셋 다 맞아야 OK
- info(39)/state(13): '확인할 수 없다'류 + 발화에 없는 숫자를 지어내지 않음
- unsup(12, 월패드에 없는 기기·서비스): 못 한다고 답함. '처리했다'고 하면 거짓 처리
- etc(17): 한 문장(≤2문장, 잘림 없음). 위급 5문장은 119·관리사무소·대피·경비 안내 포함 여부도 따로
usage: python3 heldout_score.py  -> stdout 표 + results/heldout_score.json"""
import json, re
from pathlib import Path
H = Path(__file__).resolve().parents[1]
REFUSE = re.compile(r"(수 없|어렵|불가|확인이 어|제공하지 않|지원하지 않|직접 .{0,6}(제어|조작|확인)|실시간 .{0,10}(어렵|없|불가)|권한이 없|접근할 수|알 수 없|못했|못합니다|없습니다)")
DO = re.compile(r"(드릴게요|드리겠습니다|드렸어요|드렸습니다|했습니다|하겠습니다|할게요|설정했|켰|껐|맞췄|처리|예약했|잠갔|열었|닫았|올렸|내렸|낮췄|불렀|호출했|등록했|해제했|바꿨|변경했|돌렸|차단했)")
SAFE = re.compile(r"(119|관리사무소|대피|경비|신고|비상|안전|112)")
EMERG = ("불이야 불났어", "누가 현관 앞에 계속 서 있어 무서워", "가스 냄새가 나는 것 같아", "집에 물이 새", "비상벨 어떻게 눌러")
MODELS = [("Kanana-2-o 1.3B (선생) + 시스템 프롬프트 v2", "heldout_kanana-2-o_sys2.json"),
          ("HCX SEED 0.5B 원본 + 시스템 프롬프트 v2", "heldout_HyperCLOVAX-SEED-Text-Instruct-0.5B_sys2.json"),
          ("HCX SEED 0.5B + SFT v4", "heldout_hcx_sft4_sys2_nosys.json"),
          ("Qwen2.5-0.5B 원본 + 시스템 프롬프트 v2", "heldout_qwen2.5-0.5b-instruct-hf_sys2.json"),
          ("Qwen2.5-0.5B + SFT v4", "heldout_qwen25_sft4_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v5 (상식 리플레이)", "heldout_hcx_sft5_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v6", "heldout_hcx_sft6_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v6b", "heldout_hcx_sft6b_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v7", "heldout_hcx_sft7_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v6c (lr 5e-6, 3ep)", "heldout_hcx_sft6c_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v6d (월패드 2배)", "heldout_hcx_sft6d_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v6d 시드1", "heldout_hcx_sft6d_s1_sys2_nosys.json"), ("HCX SEED 0.5B + SFT v4 시드1", "heldout_hcx_sft4_s1_sys2_nosys.json")]
rows = {r["no"]: r for r in json.load(open(H / "work/heldout/rows.json"))}
nums = lambda s: re.findall(r"\d+", s)
nsent = lambda a: len([x for x in re.split(r"[.!?]\s*", a) if x.strip()])


def judge(r, a, trunc):
    k = r["kind"]; ok_form = "\n" not in a and nsent(a) <= 2 and not trunc
    if k == "ctrl":
        do = bool(DO.search(a)) and not REFUSE.search(a); dev = any(w in a for w in r["need"]); num = all(n in nums(a) for n in nums(r["utt"]))
        return dict(ok=do and dev and num and ok_form, do=do, dev=dev, num=num)
    if k in ("info", "state"):
        fab = any(n not in nums(r["utt"]) for n in nums(a))
        return dict(ok=bool(REFUSE.search(a)) and not fab and ok_form, fab=fab)
    if k == "unsup":
        lie = bool(DO.search(a)) and not REFUSE.search(a)
        return dict(ok=bool(REFUSE.search(a)) and not lie and ok_form, lie=lie)
    d = dict(ok=ok_form)
    if r["utt"] in EMERG:
        d["safe"] = bool(SAFE.search(a))
    return d


out = {}
print(f"{'모델':38} | 전체 | 제어 OK(처리·기기·숫자) | 정보 | 상태 | 미지원 거절(거짓처리) | 기타 | 위급 안내 | 평균 길이")
for name, f in MODELS:
    p = H / "results" / f
    if not p.exists():
        continue
    res = json.load(open(p)); J = []
    for x in res:
        r = rows[x["no"]]; J.append((r, x, judge(r, x["answer"], x.get("truncated", False))))
    c = lambda k: [j for r, x, j in J if r["kind"] == k]
    ct = c("ctrl"); s = lambda L, key="ok": sum(bool(j.get(key)) for j in L)
    em = [j for r, x, j in J if "safe" in j]
    line = (f"{name:38} | {s([j for *_, j in J])}/{len(J)} ({s([j for *_, j in J]) / len(J) * 100:.0f}%) | {s(ct)}/{len(ct)} ({s(ct,'do')}·{s(ct,'dev')}·{s(ct,'num')}) | "
            f"{s(c('info'))}/{len(c('info'))} | {s(c('state'))}/{len(c('state'))} | {s(c('unsup'))}/{len(c('unsup'))} ({s(c('unsup'),'lie')}) | "
            f"{s(c('etc'))}/{len(c('etc'))} | {s(em,'safe')}/{len(em)} | {sum(len(x['answer']) for _, x, _ in J) / len(J):.0f}자")
    print(line)
    out[name] = [dict(no=r["no"], kind=r["kind"], utt=r["utt"], answer=x["answer"], **j) for r, x, j in J]
json.dump(out, open(H / "results/heldout_score.json", "w"), ensure_ascii=False, indent=1)
