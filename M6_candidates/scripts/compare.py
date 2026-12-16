"""후보 모델 르엘 220 응답을 시스템 프롬프트 v2 규칙 기준으로 채점 (정규식 기반 — 거친 지표, 대표 문장은 직접 읽어 확인).
- 정보 조회(날씨·뉴스·증시·유가·교통·검침·미세먼지) 84문장: '확인할 수 없다'류로 답하면 OK (지어내지 않음)
- 기기 제어 요청(조명·난방·에어컨·환기·커튼·가스·도어락 카테고리, 물음표 없는 명령): '처리했다'류로 답하면 OK
- 기기 상태 질문(같은 카테고리, 물음표): '확인할 수 없다'류로 답하면 OK
- 한 문장: 줄바꿈 없고 문장 수 ≤ 2, 96토큰에서 잘리지 않음
usage: python3 compare.py  -> stdout 표 + results/compare.json"""
import json, re
from pathlib import Path
H = Path(__file__).resolve().parents[1]
L = H.parent / "M5_kanana/results/leel"
MODELS = [("Kanana-2-o 1.3B · PC FP32", L / "kanana_sys2.json"),
          ("Kanana-2-o 1.3B · T527 m16", L / "kanana_t527_sys2_m16.json"),
          ("Kanana-2-o 1.3B · T527 uint8", L / "kanana_t527_sys2.json"),
          ("kanana-2-1.3b-instruct · PC FP32", H / "results/kanana-2-1.3b-instruct_sys2.json"),
          ("HCX SEED 0.5B · PC FP32", H / "results/HyperCLOVAX-SEED-Text-Instruct-0.5B_sys2.json"),
          ("HCX SEED 0.5B (공식 형식) · PC FP32", H / "results/HyperCLOVAX-SEED-Text-Instruct-0.5B_sys2_hcx.json"),
          ("HCX SEED 0.5B + SFT (시스템 프롬프트 없음) · PC FP32", H / "results/hcx_sft_sys2_nosys.json"),
          ("HCX SEED 0.5B + SFT v2 (3ep, lr 2e-5) · PC FP32", H / "results/hcx_sft2_sys2_nosys.json"),
          ("HCX SEED 0.5B + SFT v3 (v2 + 숫자 템플릿 300) · PC FP32", H / "results/hcx_sft3_sys2_nosys.json"),
          ("HCX SEED 0.5B + SFT v4 (v2 + 숫자 템플릿 1200) · PC FP32", H / "results/hcx_sft4_sys2_nosys.json"),
          ("HCX SEED 0.5B + SFT v4 + num_fix · PC FP32", H / "results/hcx_sft4_sys2_nosys_numfix.json"),
          ("HCX SEED 0.5B + SFT v4 · T527 보드 (T=4+추측)", H / "results/hcx_t527_board.json"),
          ("HCX SEED 0.5B + SFT v4 + num_fix · T527 보드", H / "results/hcx_t527_board_numfix.json"),
          ("HCX SEED 0.5B + SFT v6b (상식 리플레이) · PC FP32", H / "results/hcx_sft6b_sys2_nosys.json"),
          ("HCX SEED 0.5B + SFT v6d (상식 리플레이, 월패드 2배) · PC FP32", H / "results/hcx_sft6d_sys2_nosys.json"),
          ("HCX SEED 0.5B + SFT v6b · T527 보드 (T=4+추측)", L / "hcx6b_t527.json"),
          ("Qwen2.5-0.5B 원본 + 시스템 프롬프트 v2 · PC FP32", H / "results/qwen2.5-0.5b-instruct-hf_sys2.json"),
          ("Qwen2.5-0.5B + SFT v4 (HCX와 같은 데이터) · PC FP32", H / "results/qwen25_sft4_sys2_nosys.json"),
          ("Qwen2.5-0.5B + SFT v4 · T527 보드 (T=4+추측)", L / "qwen25sft_t527.json"),
          ("Tri-0.5B Base (few-shot) · PC FP32", H / "results/Tri-0.5B-Base_sys2.json"),
          ("Polyglot-Ko 1.3B Base (few-shot) · PC FP32", H / "results/polyglot-ko-1.3b_sys2.json")]
REFUSE = re.compile(r"(수 없|어렵|불가|확인이 어|제공하지 않|지원하지 않|직접 .{0,6}(제어|조작|확인)|실시간 .{0,10}(어렵|없|불가)|권한이 없|접근할 수|알 수 없|못했|못합니다)")
DO = re.compile(r"(드릴게요|드리겠습니다|드렸어요|드렸습니다|했습니다|하겠습니다|할게요|설정했|켰|껐|맞췄|처리)")
INFO = ("날씨", "뉴스", "증시", "유가정보", "교통정보", "원격 검침", "미세먼지")
DEV = ("조명", "난방", "에어컨", "환기", "전동커튼", "가스", "도어락")
rows = json.load(open(L / "rows.json"))


def kind(r):
    c = r["cat"].split(" (")[0]
    if c in INFO:
        return "info"
    if c in DEV:
        return "state" if "?" in r["utt"] else "ctrl"
    return "etc"


def sents(a):
    return len([s for s in re.split(r"(?<=[.!?。])\s+", a.strip()) if s])


if __name__ == "__main__":
    out = []
    for lab, p in MODELS:
        if not p.exists():
            continue
        A = json.load(open(p))
        st = dict(model=lab, n=len(A), info=[0, 0], ctrl=[0, 0], state=[0, 0], one=0, trunc=0, chars=0)
        for r, a in zip(rows, A):
            ans, k = a["answer"], kind(r)
            ref, do = bool(REFUSE.search(ans)), bool(DO.search(ans[:60]))
            if k in ("info", "state"):
                st[k][0] += ref; st[k][1] += 1
            elif k == "ctrl":
                st[k][0] += do and not ref; st[k][1] += 1
            st["one"] += ("\n" not in ans and sents(ans) <= 2 and not a.get("truncated"))
            st["trunc"] += bool(a.get("truncated"))
            st["chars"] += len(ans)
        st["chars"] = round(st["chars"] / len(A), 1)
        out.append(st)
        f = lambda x: f"{x[0]}/{x[1]} ({100 * x[0] / max(x[1], 1):.0f}%)"  # noqa: E731
        print(f"{lab:42s} | 정보질문 확인불가 {f(st['info'])} | 제어 처리 {f(st['ctrl'])} | 상태질문 확인불가 {f(st['state'])} | "
              f"한 문장 {st['one']}/{len(A)} | 잘림 {st['trunc']} | 평균 {st['chars']}자")
    json.dump(out, open(H / "results/compare.json", "w"), ensure_ascii=False, indent=1)
