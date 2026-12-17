"""md 문서 → HTML (표지 그래픽 + 본문 변환). 사용: python3 tools/build_report_html.py [report|worklog]"""
import html
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
import sys

CFG = {
    "report": dict(
        md="EXPERIMENT_REPORT.md", out="EXPERIMENT_REPORT.html", title="T527 LLM 실험 보고서",
        search="Allwinner T527 NPU에 한국어 소형 LLM을 올린 실험 보고서입니다. 실험 설계, 모델 선정, 26개 실험의 왜·어떻게·결과·논의·결정, 일반상식 망각 검증, 예상 질문과 답(부록 D), 종합 결과와 한계를 담았습니다. 맨 위에 구성별 문장당 시간 막대와 진행 단계가 있고, 아래는 표가 많은 긴 문서입니다. 연구 보고서, 실험 노트, 엔지니어링 리포트.",
        meta="실험 보고서 · 2026-07-15 ~ 2026-12-16 · T527 데브킷 실측",
        h1="T527 NPU에서 한국어 LLM이 문장당 2.98초에 답한다: 0.5B 모델을 월패드 데이터로 미세조정한 구성",
        lede="모델 전체를 NB 하나로 만드는 방식은 오차가 쌓여 실패했습니다. 층 단위 분할, 부분 int16, 다토큰 일괄 처리와 추측 검증, 그리고 작은 모델 SFT까지 이어진 결론입니다. 12월 16일 검증에서 SFT가 일반상식을 87%에서 30%로 잃은 문제가 드러나, 상식 리플레이로 78%까지 되돌리는 중입니다(E24~E26).",
        hero="르엘 220문장, 보드 실측 문장당 시간",
        bars=[("Kanana uint8, 시스템 프롬프트 없음", 39.3, "FP32와 같은 답 0/220"),
              ("Kanana m16 (MLP int16)", 22.7, "같은 답 90/220 · TF 92.5%"),
              ("Kanana uint8 + 시스템 프롬프트 v2", 11.8, "같은 답 45/220 · TF 86.9%"),
              ("Kanana 4토큰 + 추측 검증", 9.7, "같은 답 82/220 · TF 91.2%"),
              ("HCX 0.5B SFT, 4토큰 + 추측 검증", 2.98, "같은 답 194/220 · TF 99.3%")],
        steps=[("7/15", "조사·계획", "공개 사례 0건, 검증 사다리"), ("7/16", "SmolLM2", "Acuity 축 버그 → FP32 32/32"),
               ("7/20–8/11", "Qwen2.5 통 NB", "INT8 전용 확인, 오차 누적으로 한계"),
               ("12/11", "Qwen3.5 → Kanana", "층 단위 분할 + host fp32"),
               ("12/12–14", "Kanana 보드", "MLP int16, 4토큰 + 추측 검증"),
               ("12/14", "HCX 0.5B + SFT", "문장당 2.98초, TF 99.3%"),
               ("12/15", "검증·앱", "held-out 87%, 자유 생성 194/220, 대화 앱"),
               ("12/16", "일반상식", "망각 87→30%, 리플레이 v6 78%")]),
    "worklog": dict(
        md="WORKLOG_2026-12-14.md", out="WORKLOG_2026-12-14.html", title="작업 기록 12월 14일",
        search="2026년 12월 14일 하루 동안 T527 보드에서 Kanana 속도를 올리고, 후보 모델을 비교하고, HyperCLOVA X SEED 0.5B를 미세조정해 보드에 올린 작업 기록입니다. 결과표, 시간순 진행, 실패한 시도, 실수와 교훈, 갈림길마다의 판단 과정, 재현 명령을 담았습니다. 작업 일지, 엔지니어링 로그.",
        meta="작업 기록 · 2026-12-14 · T527 데브킷 실측",
        h1="하루 만에 문장당 22.7초에서 2.98초로: Kanana를 다듬다가 작은 HCX를 길들이는 쪽으로 방향을 바꾼 날",
        lede="오전에는 Kanana 1.3B의 정밀도와 호출 방식을 바꿔 9.7초까지 줄였고, 오후에는 후보 모델을 비교한 뒤 HCX 0.5B를 미세조정해 보드에 올렸습니다. 무엇을 왜 골랐는지, 무엇이 안 됐는지, 어디서 실수했는지까지 적었습니다.",
        hero="르엘 220문장, 보드 실측 문장당 시간 (이날 측정)",
        figs=[("8.03", "생성 tok/s (이날 계산식, 목표 3)"), ("99.3%", "TF 일치율"), ("194/220", "PC FP32와 같은 답"), ("0.59GB", "NB 48개 총량")],
        bars=[("Kanana m16 (아침 기준)", 22.7, "TF 92.5% · 생성 1.23 tok/s"),
              ("Kanana 4토큰 + 추측 검증", 9.7, "TF 91.2% · 생성 1.96 tok/s"),
              ("HCX 0.5B SFT, 4토큰, 추측 없음", 4.82, "앞 40문장 · 생성 3.88 tok/s"),
              ("HCX 0.5B SFT, 4토큰 + 추측 검증", 2.98, "TF 99.3% · 생성 8.03 tok/s")],
        steps=[("오전", "uint8 vs int16, B1·B2", "m16 유지 결정"), ("오전", "16토큰 NB, 후보 5종", "호출 비용이 핵심, 작은 모델 탐색"),
               ("14:31", "네 가지 동시 진행 지시", "17:00 마감, CPU·GPU·보드 병렬"),
               ("14:40–15:40", "T=4 NB·실행기, HCX SFT v1·v2", "9.7초, 규칙 13→94%"),
               ("15:40–16:45", "범위 패치, SFT v3·v4", "패치 실패, 숫자는 num_fix"),
               ("17:00 이후", "HCX 보드 이식", "2.98초, TF 99.3%")]),
    "guide": dict(
        md="GUIDE_양자화_보드실행.md", out="GUIDE_양자화_보드실행.html", title="따라 하기: LLM 양자화와 T527 보드 실행",
        search="한국어 소형 LLM(HyperCLOVA X SEED 0.5B)을 층 단위로 잘라 Acuity로 양자화하고 T527 NPU 보드에서 돌리는 전 과정을 처음 보는 사람이 그대로 따라 할 수 있게 쓴 가이드입니다. 원리(양자화, calib, KL divergence, 층 분할), 사용 도구, 단계별 명령, 결과 읽는 법, 자주 나는 오류를 담았습니다. 기술 가이드, 튜토리얼, 런북.",
        meta="따라 하기 가이드 · 2026-12-16 · 저장소 t527-llm 스크립트 기준",
        h1="한국어 LLM을 양자화해서 T527 보드 NPU에서 돌리는 법: 원리부터 명령어까지",
        lede="모델을 층마다 어텐션과 MLP로 잘라 ONNX 48개를 만들고, Acuity로 어텐션은 uint8, MLP는 int16으로 양자화해 NB를 만든 뒤, 보드의 C 실행기가 CPU(fp32 덧셈·정규화·lm_head)와 NPU(층 계산)를 번갈아 부릅니다. 각 단계의 명령과 이유를 순서대로 적었습니다.",
        hero="HCX 0.5B 한 층의 NPU 시간 (보드 실측, 4토큰) — 정밀도에 따라",
        unit="ms",
        sub="HCX 0.5B 한 층(4토큰)을 정밀도별로 따로 잰 NPU 시간. 짧을수록 좋음.",
        bars=[("어텐션 int16", 16.6, "uint8보다 5배 느림 → 쓰지 않음"),
              ("MLP int16", 9.73, "튀는 값(±600)을 담으려고 사용"),
              ("어텐션 uint8", 3.11, "채택"),
              ("MLP int16 + 어텐션 uint8 (채택 조합)", 12.8, "한 층씩 따로 잰 합 · 24층 연속 실행 실측은 NPU 0.24초")],
        steps=[("준비", "Docker·보드 연결", "qwen35-env:gpu, t527-npu:v1.2, adb"), ("선택", "SFT", "월패드 응답 미세조정"),
               ("1단계", "make_board.py", "층별 ONNX 48개 + calib + host.bin"),
               ("2단계", "build_all.sh", "Acuity import → quantize → export"),
               ("3단계", "실행기 컴파일", "NDK clang, VIPLite"),
               ("4단계", "stage.py", "보드로 복사 0.59GB"),
               ("5단계", "board_test.sh", "TF·르엘 생성·디코딩·채점")]),
    "weekly": dict(
        md="WEEKLY_261217.md", out="WEEKLY_261217.html", title="주간보고 261217 — 온디바이스 LLM",
        search="AI LAB 주간보고(26.12.14~12.18) 중 김희수의 온디바이스 LLM 항목입니다. 1부는 위키에 붙여 넣는 요약·금주·차주, 2부는 파트장 예상 질문 41개와 답(목적, 양자화, 속도, 모델 선정, 데이터, 평가 신뢰도, 배포·리스크)입니다. 주간보고, 업무 보고, Q&A.",
        meta="주간보고 · 26.12.14 ~ 26.12.18 · T527 데브킷 실측",
        h1="T527 NPU에서 한국어 LLM 3종 원본·파인튜닝 보드 비교: 이번 주 결과와 예상 질문 41개",
        lede="1부는 위키 댓글에 그대로 붙여 넣는 주간보고, 2부는 파트장님 예상 질문과 답입니다. 숫자는 모두 실측이고, 추정은 따로 표시했습니다.",
        hero="보드 실측 생성 TPS (르엘 220 평균, 높을수록 빠름)", unit="TPS",
        sub="(답 토큰 − 1) ÷ (총 시간 − TTFT). 토크나이저가 달라 모델끼리 그대로 비교하면 안 됨.",
        bars=[("Kanana + 시스템 프롬프트", 2.5, "TTFT 6.3초 · PC와 같은 답 45/220"),
              ("Kanana MLP int16", 1.25, "TTFT 12.7초 · 같은 답 90/220"),
              ("Kanana 4토큰 + 추측 검증", 1.8, "TTFT 3.2초 · 같은 답 82/220"),
              ("Qwen2.5 0.5B 파인튜닝", 7.9, "TTFT 1.0초 · 같은 답 134/220 (토큰이 잘게 쪼개짐)"),
              ("HCX 0.5B 파인튜닝 v4", 7.2, "TTFT 1.03초 · 같은 답 194/220 · \"거실 조명을 켜 드렸습니다.\" 2.05초")],
        steps=[("12/11", "층 단위 분할", "ATT·MLP NB + CPU fp32"), ("12/12–14", "Kanana 보드", "MLP int16, 4토큰 + 추측"),
               ("12/14", "HCX 0.5B SFT", "7.5 TPS, TF 99.3%"), ("12/15", "검증·앱", "새 시험셋 87%, 대화 앱"),
               ("12/16", "일반상식", "망각 87→28%, 리플레이 76%")]),
    "quant": dict(
        md="LLM_양자화_완전해설.md", out="LLM_양자화_완전해설.html", title="LLM 양자화 완전 해설 — T527 NPU",
        search="한국어 소형 LLM(HCX SEED 0.5B, Qwen2.5 0.5B, Kanana 1.3B)을 Allwinner T527 NPU에 올리기 위해 한 양자화를 처음 보는 사람도 이해하고 재현할 수 있게 쓴 해설서입니다. LLM 구조, 양자화 수식(uint8 asymmetric affine, int16 dynamic fixed point), calib과 KL divergence, 통짜 NB가 실패한 이유, 층 분할 아이디어의 출처, 어텐션·MLP NB 분할 방법, Acuity pegasus 명령과 인자, 보드 C 실행기, 검증 지표, 재현 체크리스트를 그림과 함께 담았습니다. 기술 해설, 튜토리얼, 엔지니어링 문서.",
        meta="해설서 · 2026-12-17 · 근거: 실험 기록 E1~E26, 스크립트, 보드 실측",
        h1="LLM 양자화 완전 해설: 통짜 NB는 왜 실패했고, 층을 어떻게 나눠 T527 NPU에서 돌렸나",
        lede="모델 전체를 NB 하나로 만들면 도구 버그, 8비트 한계, 오차 누적 때문에 답이 0/32였습니다. 층마다 어텐션 NB와 MLP NB로 자르고, 범위가 넓은 덧셈·정규화·어휘 점수는 CPU fp32로 남기고, MLP만 int16으로 해서 PC 원본과 다음 토큰 99.3% 일치에 도달했습니다. 기초 개념부터 명령어까지 순서대로 설명합니다.",
        hero="보드에서 PC 원본과 같은 다음 토큰 비율 (높을수록 양자화 손실이 적음)", unit="%",
        sub="르엘 220문장 teacher forcing 기준. 7월 통짜 NB만 32칸 비교.",
        figs=[("0/32 → 99.3%", "통짜 NB → 층 분할 + MLP int16"), ("48개", "HCX NB (층마다 어텐션·MLP)"), ("0.59GB", "NB 총량 (상한 약 1.75GB)"), ("7.2 TPS", "생성 속도, TTFT 1.03초")],
        bars=[("7월 통짜 NB uint8 (SmolLM2, 32칸)", 0, "0/32 · 도구 축 버그 고친 뒤에도"),
              ("Kanana 층 분할, 전부 uint8", 86.9, "MLP 값 ±600이 ±10으로 잘림"),
              ("Kanana 층 분할 + MLP int16 + calib 288", 92.5, "PC와 같은 답 45 → 90/220"),
              ("Qwen2.5 0.5B 파인튜닝 (어텐션도 int16)", 97.3, "같은 답 134/220"),
              ("HCX 0.5B 파인튜닝 (어텐션 uint8 + MLP int16)", 99.3, "같은 답 194/220 · 생성 7.2 TPS")],
        steps=[("7/15", "연산 지원 확인", "33개 중 30개 그대로"), ("7/16", "통짜 NB", "축 버그 → fp32 32/32, uint8 0/32"),
               ("7/20", "정밀도·lm_head 분리", "int16 보드 포화, CPU lm_head로 첫 의미 토큰"),
               ("8/11", "보정 7종", "첫 토큰만 회복 → 층 분할 보류"),
               ("12/11", "층 분할", "Qwen3.5 블록 NB → Kanana ATT/MLP 분할"),
               ("12/12", "MLP int16", "massive activation, calib 288"),
               ("12/14", "4토큰 + 추측 검증", "HCX TF 99.3%")]),
}
C = CFG[sys.argv[1] if len(sys.argv) > 1 else "report"]
md = (ROOT / C["md"]).read_text()
# 맨 위 제목과 메타 줄은 표지로 따로 그림
body_md = md.split("\n---\n", 1)[1]
# python-markdown은 중첩 목록에 4칸 들여쓰기가 필요함: 목록 줄의 2칸 단위 들여쓰기를 4칸 단위로
_out, _fence = [], False
for _l in body_md.split("\n"):
    if _l.lstrip().startswith("```"):
        _fence = not _fence
    elif not _fence:   # 코드 블록 안은 건드리지 않음
        _l = re.sub(r"^((?:  )+)(?=(?:- |\d+\. ))", lambda m: "    " * (len(m.group(1)) // 2), _l)
    _out.append(_l)
body_md = "\n".join(_out)
body = markdown.markdown(body_md, extensions=["fenced_code", "tables", "toc", "sane_lists"])
body = re.sub(r"<table>", '<div class="scroll"><table>', body).replace("</table>", "</table></div>")
secs = re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>', body)
NUM = re.compile(r"^[0-9]+\. ")
nav = "".join('<a href="#%s">%s</a>' % (i, html.escape(NUM.sub("", t))) for i, t in secs)

bars = C["bars"]
mx = max(b[1] for b in bars)
barh = "".join(
    f'<div class="br{" win" if i == len(bars) - 1 else ""}"><span class="bl">{n}</span>'
    f'<span class="bt"><span class="bf" style="width:{v / mx * 100:.1f}%"></span></span>'
    f'<span class="bv">{v:g}{C.get("unit", "초")}</span><span class="bn">{note}</span></div>' for i, (n, v, note) in enumerate(bars))

FIGS = C.get("figs", [("7.2", "생성 TPS (HCX 파인튜닝 v4)"), ("99.3%", "TF 일치율"), ("194/220", "PC FP32와 같은 답"), ("0.59GB", "NB 48개 총량")])
figh = "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in FIGS)
steps = C["steps"]
steph = "".join(f'<li><b>{d}</b><span class="sn">{n}</span><span class="sd">{t}</span></li>' for d, n, t in steps)

page = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{C["title"]}</title>
<meta name="claude:search" content="{C["search"]}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&family=Noto+Sans+KR:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#07130d);--ink:light-dark(#0b0b10,#e9f3ee);--mut:light-dark(#4d5560,#a3b3ab);--line:light-dark(#dfe6e2,#21342a);--g:light-dark(#00a862,#2fd08a);--gband:light-dark(#00a862,#0b5a37);--mist:light-dark(#eafaf2,#0d2318);--onb:#ffffff}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 Inter,"Noto Sans KR",system-ui,sans-serif;overflow-x:clip}}
.band{{padding-block:clamp(28px,4vw,56px);padding-left:max(5vw,16px);padding-right:max(5vw,16px)}}
.w{{max-width:1240px;margin:0 auto}}
h1,h2,h3,h4{{font-family:"Space Grotesk","Noto Sans KR",sans-serif;font-weight:700;line-height:1.15}}
h1{{font-size:clamp(30px,4.4vw,50px);line-height:1.05;margin:0 0 14px;letter-spacing:-.01em}}
.meta{{color:var(--mut);font-size:15px;margin:0 0 8px}}
.lede{{font-size:18px;max-width:62ch;margin:0}}
.hero{{background:var(--gband);color:var(--onb)}}
.hero h2{{margin:0 0 4px;font-size:20px;color:var(--onb)}}
.hero p.sub{{margin:0 0 16px;opacity:.9;font-size:15px}}
.br{{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr) 4.2em;gap:4px 14px;align-items:center;margin:10px 0}}
.bl{{font-size:15px}}.bt{{background:rgba(255,255,255,.18);height:26px;border-radius:4px;overflow:hidden}}
.bf{{display:block;height:100%;background:rgba(255,255,255,.55)}}
.win .bf{{background:#fff}}.win .bl,.win .bv{{font-weight:800}}
.bv{{font:700 18px "Space Grotesk",sans-serif;text-align:right;font-variant-numeric:tabular-nums}}
.bn{{grid-column:2/4;font-size:13px;opacity:.85;margin-top:-4px}}
@media(max-width:640px){{.br{{grid-template-columns:minmax(0,1fr) 4.2em}}.bl{{grid-column:1/3}}.bt{{grid-column:1}}.bn{{grid-column:1/3}}}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,10em),1fr));gap:0;border-top:1px solid rgba(255,255,255,.35);margin-top:22px}}
.figs div{{padding:12px 14px 0 0}}.figs b{{display:block;font:700 30px "Space Grotesk",sans-serif}}.figs span{{font-size:14px;opacity:.9}}
figure{{margin:22px 0}}figure svg{{max-width:100%;height:auto;display:block}}figcaption{{color:var(--mut);font-size:14px;margin-top:6px}}
ol.steps{{list-style:none;padding:0;margin:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,11em),1fr));gap:0;border-top:3px solid var(--ink)}}
ol.steps li{{padding:12px 14px 4px 0;border-right:1px solid var(--line)}}ol.steps li:last-child{{border-right:0}}
ol.steps b{{display:block;font:700 14px "Space Grotesk",sans-serif;color:var(--mut)}}
.sn{{display:block;font-weight:700;font-size:16px}}.sd{{display:block;font-size:14px;color:var(--mut)}}
ol.steps li:last-child .sn{{color:var(--g)}}
nav.scroll{{display:flex;gap:6px;overflow-x:auto;padding:10px 0;border-bottom:1px solid var(--line);background:var(--bg)}}
nav.scroll a{{flex:none;color:var(--ink);text-decoration:none;font-size:14px;padding:10px 12px;border-radius:999px;border:1px solid var(--line);min-height:44px;display:flex;align-items:center}}
nav.scroll a:hover,nav.scroll a:focus-visible{{border-color:var(--g);outline:none;background:var(--mist)}}
@media(min-width:900px){{nav.scroll{{position:sticky;top:0;z-index:5}}}}
html{{scroll-padding-top:72px}}
article{{max-width:880px}}
article h2{{font-size:clamp(24px,3vw,32px);margin:48px 0 12px;padding-top:14px;border-top:3px solid var(--ink)}}
article h3{{font-size:21px;margin:30px 0 8px}}
article h4{{font-size:18px;margin:30px 0 8px;padding:10px 14px;background:var(--mist);border-radius:6px}}
article p,article li{{max-width:70ch}}
article ul,article ol{{padding-left:1.3em}}article li{{margin:3px 0}}
article blockquote{{margin:16px 0;padding:12px 16px;border-left:3px solid var(--g);background:var(--mist);border-radius:0 6px 6px 0}}
article blockquote p{{margin:6px 0}}
article strong{{font-weight:700}}
code{{font:14px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--mist);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}}
pre{{background:var(--mist);border-radius:6px;padding:12px 14px;overflow-x:auto;line-height:1.5;margin:12px 0}}
pre code{{background:none;padding:0;font-size:13px;overflow-wrap:normal;white-space:pre}}
.scroll{{overflow-x:auto}}
article .scroll{{margin:12px 0 18px;border:1px solid var(--line);border-radius:8px}}
table{{border-collapse:collapse;width:100%;font-size:15px}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{background:var(--mist);font-weight:600;white-space:nowrap}}
tr:last-child td{{border-bottom:0}}
hr{{border:0;border-top:1px solid var(--line);margin:32px 0}}
footer{{color:var(--mut);font-size:14px;border-top:1px solid var(--line)}}
@media(max-width:600px){{table{{font-size:13px}}}}
</style></head><body>
<header class="band"><div class="w">
<p class="meta">{C["meta"]}</p>
<h1>{C["h1"]}</h1>
<p class="lede">{C["lede"]}</p>
</div></header>
<section class="band hero"><div class="w">
<h2>{C["hero"]}</h2>
<p class="sub">{C.get("sub", "입력 처리와 생성을 합친 문장 하나의 평균 시간. 짧을수록 좋음.")}</p>
{barh}
<div class="figs">{figh}</div>
</div></section>
<section class="band" style="padding-bottom:8px"><div class="w">
<ol class="steps">{steph}</ol>
</div></section>
<div class="band" style="padding-block:0"><div class="w"><nav class="scroll" aria-label="섹션">{nav}</nav></div></div>
<main class="band" style="padding-top:8px"><div class="w"><article>
{body}
</article></div></main>
<footer class="band"><div class="w">원문: t527-llm/{C["md"]} · 생성: tools/build_report_html.py · 르엘 답변별 결과와 시간은 「르엘 시나리오 응답 비교」 페이지.</div></footer>
</body></html>"""
(ROOT / C["out"]).write_text(page)
print("wrote", ROOT / C["out"], len(page), "bytes", len(secs), "sections")
