"""르엘 Agent1.0 시나리오 220문장 결과 → HTML 표 (M5_kanana/leel_test.html)."""
import html
import json
import re
from collections import Counter, OrderedDict
from pathlib import Path

R = Path("/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/results/leel")
OUT = Path("/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/leel_test.html")
rows = json.load(open(R / "rows.json"))
COLS = [("qwen", "Qwen3.5-0.8B · PC FP32"), ("qwen35_pc64", "Qwen3.5-0.8B · PC FP32 (64토큰, 보드와 같은 조건)"),
        ("qwen35_t527", "Qwen3.5-0.8B · T527 보드"), ("qwen25_pc", "Qwen2.5-0.5B · PC FP32 (기본 템플릿)"),
        ("qwen25_t527", "Qwen2.5-0.5B · T527 보드 (4토큰 일괄 + 추측 검증)"), ("kanana", "Kanana · PC FP32"), ("kanana_t527", "Kanana · T527 NPU"),
        ("kanana_sys", "Kanana · PC FP32 + 시스템 프롬프트"), ("kanana_t527_sys", "Kanana · T527 NPU + 시스템 프롬프트"),
        ("kanana_sys2", "Kanana · PC FP32 + 시스템 프롬프트 v2"), ("kanana_t527_sys2", "Kanana · T527 NPU + 시스템 프롬프트 v2"),
        ("kanana_t527_sys2_m16", "Kanana · T527 NPU + v2 · MLP int16"),
        ("kanana_t527_sys2_pf4", "Kanana · T527 NPU + v2 · 4토큰 일괄 + 추측 검증 (최신, 빠름)"),
        ("hcx_base_pc", "HCX SEED 0.5B 원본 (학습 전) · PC FP32 + 시스템 프롬프트 v2"),
        ("hcx_sft4_pc", "HCX SEED 0.5B + SFT v4 + 숫자 복원 · PC FP32 (시스템 프롬프트 없음)"),
        ("hcx_t527_board", "HCX SEED 0.5B + SFT v4 + 숫자 복원 · T527 보드 (2.98s/문장)")]
COLS = [(k, t) for k, t in COLS if (R / f"{k}.json").exists()]
M = {k: {r["no"] + r["utt"]: r for r in json.load(open(R / f"{k}.json"))} for k, _ in COLS}

# 문장별 시간: 보드 열은 실행기 로그("[i/220] prompt P tok, gen G tok, S s"), PC 열은 leel_time_pc.py 재측정(PC CPU 8스레드)
W = R.parent.parent / "work"
BOARD_LOG = {"kanana_t527": W / "board/run_leel.log", "kanana_t527_sys2": W / "board/sys2/run_leel.log",
             "kanana_t527_sys2_m16": W / "board/run_leel_m16.log", "kanana_t527_sys2_pf4": W / "board/pf4/run_leel.log",
             "hcx_t527_board": W / "hcx/res/run_leel.log",
             "qwen35_t527": W / "qwen35/res/run_leel.log", "qwen25_t527": W / "qwen25/res/run_leel.log"}
TM = {}   # col -> {key: (sec, n_new, where)}
for k, _ in COLS:
    lg = BOARD_LOG.get(k)
    if lg and lg.exists():
        d = {}
        for m in re.finditer(r"^\[(\d+)/220\] prompt (\d+) tok, gen (\d+) tok, ([\d.]+)s", lg.read_text(), re.M):
            r = rows[int(m.group(1)) - 1]
            d[r["no"] + r["utt"]] = (float(m.group(4)), int(m.group(3)), "보드")
        TM[k] = d
    elif (R / "time" / f"{k}.json").exists():
        TM[k] = {x["no"] + x["utt"]: (x["sec"], x["n_new"], x.get("where", "PC CPU")) for x in json.load(open(R / "time" / f"{k}.json"))}


def tsum(k):
    d = TM.get(k)
    if not d:
        return '<span class="tm">시간 미측정</span>'
    sec = sum(v[0] for v in d.values()); n = sum(v[1] for v in d.values()); w = next(iter(d.values()))[2]
    return f'<span class="tm">{w} · 평균 {sec / len(d):.1f}초/문장 · {n / sec:.1f} TPS ({len(d)}문장)</span>'
HEAD = "T527 보드의 양자화 Kanana: MLP를 int16으로 바꾸자 220문장 중 90문장이 PC 원본과 토큰까지 같아졌다 (기존 45)"
INTRO = """<p>엑셀 '시나리오' 시트의 사용자 발화문 220개를 세 가지로 돌렸습니다: Qwen3.5-0.8B·Kanana-2-o-1.3B 원본(PC, FP32)과, <b>Kanana를 T527 NPU용으로 양자화(uint8 + 9·12·31층 int16)해서 보드에서 직접 돌린 결과</b>입니다. 보드는 C 실행기가 NB 64개(층마다 어텐션·MLP)를 올려 두고 한 토큰씩 생성합니다. 토큰당 약 0.37초(NPU 326ms + 나머지 CPU), 96토큰 답변 하나에 40초.</p>
<div class="two">
<div class="note"><b>잘 된 것</b><br>보드 답변도 요청 뜻은 PC 원본과 비슷하게 알아듣습니다. "충전 상태 어때?" → 어떤 기기인지 되묻기, "전체 난방 켜 줘" → 보일러/에어컨 중 무엇인지 묻기 등 흐름이 같습니다. 답이 토큰까지 똑같은 경우는 0/220이고 평균 앞 5토큰까지만 같지만, 이는 긴 답변에서 작은 오차가 한 번 갈리면 이후 문장이 달라지기 때문입니다.</div>
<div class="note"><b>문제: '할 수' 뒤에서 끊김 (110/220)</b><br>PC 원본은 "할 수" 다음에 " 없습니다"를 41~93% 확률로 고르는데, 보드는 거의 항상 줄바꿈을 골라 "확인은 직접 할 수 ⏎ 다음 중…"처럼 문장이 잘립니다. 보드 C 실행기 대신 vpm_run으로 따로 돌려도 똑같이 재현되어 <b>양자화 오차</b>로 확인했습니다. 원인: ' 수' 토큰은 11~30층 MLP 출력이 ±600까지 튀는데(massive activation), 캘리브레이션 20샘플에 이 토큰이 없어 uint8 범위가 ±10으로 잡혀 잘렸습니다. ' ', '.', '<|im_start|>', 숫자, 줄바꿈 토큰도 같은 현상이 있습니다.</div>
</div>
<div class="two">
<div class="note"><b>시스템 프롬프트 v2 + T527 (권장 구성)</b><br>역할: 한 문장 존댓말, 기기 제어는 장소·기기명을 넣어 처리 결과로, 조회 정보(상태·시각·날씨·교통 등)는 지어내지 말 것, 예약은 앱 안내. 보드 결과 220문장 중 <b>45문장이 PC 원본과 토큰까지 동일</b>, '할 수' 끊김 <b>0건</b>. 답이 짧아(평균 약 13토큰) 문장당 약 9초. 예: "지금 몇 시야?" → "현재 시각은 확인할 수 없습니다." (PC와 동일), "전체 조명 켜 줘" → "전체 조명을 켜 드렸습니다."</div>
<div class="note"><b>개선: MLP 전부 int16 (최신 열)</b><br>' 수' 같은 토큰에서 MLP 출력이 ±600까지 튀는 massive activation을 담도록, 학습형 문장 48개(르엘 문장 제외)·288샘플로 캘리브레이션을 다시 하고 MLP 32개를 int16으로 바꿨습니다(어텐션은 uint8 유지). 블록 단위로 재면 ' 수' 위치 MLP가 uint8은 566→18로 잘리던 것이 int16은 cos 1.0000. 보드 결과: 토큰까지 같은 답 <b>45→90</b>, 응답 유형 일치 169→183, FP32 토큰을 강제로 넣었을 때 다음 토큰 일치율 86.9%→<b>92.5%</b>. "주방 불 켜져있어?" → "주방 조명 상태는 현재 확인할 수 없습니다."(기존: "제어해 드렸습니다"). 대신 토큰당 NPU 772ms(기존 약 370ms), 문장당 평균 22.7초.</div>
<div class="note"><b>시도했지만 효과 없던 것</b><br>① uint8을 새 캘리브레이션(이상치 포함)으로 다시 양자화: 범위가 ±600으로 넓어져 평범한 값 해상도가 무너짐(체인 top1 77.5→63%). ② 평소 uint8, 잘림이 생긴 층만 int16으로 다시 계산(폴백): 다음 토큰 일치율 86.3%로 기존과 같음 — 기존 uint8 MLP는 평범한 토큰에서도 오차가 있었음. ③ 어텐션까지 전부 int16: NB 총량 약 1.8GB에서 보드가 로드 중 멈춤(약 1.75GB가 한계).</div>
</div>
<p class="note" style="margin-top:14px">위 표의 열 버튼으로 보고 싶은 열만 켜고 끌 수 있습니다. 시스템 프롬프트 v1은 상태를 지어내는 답("네, 주방 불은 켜져 있습니다")이 많아 v2로 바꿨습니다.</p>"""


def agree(a, b):
    """T527 vs FP32: identical answers, and mean matching-prefix tokens (None if token ids are missing)"""
    same = pre = n = 0
    ids = True
    for key, ra in M[a].items():
        rb = M[b].get(key)
        if not rb:
            continue
        if "new_ids" in ra and "new_ids" in rb:
            x, y = ra["new_ids"], rb["new_ids"]
            k = 0
            while k < min(len(x), len(y)) and x[k] == y[k]:
                k += 1
            same += (x == y); pre += k
        else:  # token ids not saved (e.g. HCX PC run): compare the answer text
            ids = False
            same += ra["answer"].strip() == rb["answer"].strip()
        n += 1
    return n, same, (pre / max(n, 1) if ids else None)

REFUSE = re.compile(r"(수 없|어렵|불가능|확인이 어|제공하지 않|직접 .{0,6}(제어|조작|확인)|실시간 .{0,10}(어렵|없|불가)|권한이 없|접근할 수|알 수 없)")
DO = re.compile(r"(드릴게요|드리겠습니다|드렸어요|드렸습니다|했습니다|하겠습니다|할게요|설정했|켰|껐|맞췄)")


def tag(a):
    r, d = bool(REFUSE.search(a)), bool(DO.search(a[:60]))
    if d and not r:
        return "수행형"
    if r:
        return "못 한다/안내"
    return "일반 답변"


def esc(s):
    return html.escape(s.replace("\ufffd", "")).replace("\n", "<br>")


def cell(r, k):
    if r is None:
        return f'<td class="ans c-{k} miss">(결과 없음)</td>', "없음"
    a = r["answer"].strip()
    t = tag(a)
    tail = ' <span class="cut">…(96토큰에서 잘림)</span>' if r["truncated"] else ""
    tv = TM.get(k, {}).get(r["no"] + r["utt"])
    tm = (f'<span class="tm">{tv[0]:.1f}초 · {tv[1]}토큰 · {tv[1] / tv[0]:.1f} TPS</span>' if tv and tv[0] > 0
          else '<span class="tm">시간 미측정</span>')
    return f'<td class="ans c-{k}">{tm}<span class="tg t{["수행형","못 한다/안내","일반 답변"].index(t)}">{t}</span>{esc(a)}{tail}</td>', t


cats = OrderedDict()
for r in rows:
    cats.setdefault(re.sub(r"\s*\(\d+개\)", "", r["cat"]), []).append(r)

cnt = {k: Counter() for k, _ in COLS}
body = []
for c, rs in cats.items():
    trs = []
    for r in rs:
        key = r["no"] + r["utt"]
        cells = []
        for k, _ in COLS:
            c_, t_ = cell(M[k].get(key), k)
            cnt[k][t_] += 1
            cells.append(c_)
        trs.append(f'<tr data-s="{html.escape((c + r["utt"] + r["exp"]).lower())}"><td class="n k1">{esc(r["no"])}</td>'
                   f'<td class="u k2">{esc(r["utt"])}</td><td class="e k3">{esc(r["exp"])}</td>{"".join(cells)}</tr>')
    body.append(f'<tbody class="grp" data-c="{html.escape(c)}"><tr class="ch"><th colspan="{3 + len(COLS)}"><span class="sl">{esc(c)} <span>{len(rs)}문장</span></span></th></tr>' + "".join(trs) + "</tbody>")

pairs = [("kanana_t527", "kanana", "시스템 프롬프트 없음"), ("kanana_t527_sys", "kanana_sys", "시스템 프롬프트 v1"), ("kanana_t527_sys2", "kanana_sys2", "시스템 프롬프트 v2"),
         ("kanana_t527_sys2_m16", "kanana_sys2", "시스템 프롬프트 v2 · MLP 전부 int16"),
         ("kanana_t527_sys2_pf4", "kanana_sys2", "v2 · 4토큰 일괄 + 추측 검증"),
         ("hcx_t527_board", "hcx_sft4_pc", "HCX SEED 0.5B SFT v4 (보드 vs PC)"),
         ("qwen35_t527", "qwen35_pc64", "Qwen3.5-0.8B (보드 vs PC)"), ("qwen25_t527", "qwen25_pc", "Qwen2.5-0.5B (보드 vs PC)")]
ag = [(lab,) + agree(a, b) for a, b, lab in pairs if a in M and b in M]
AGREE = ("" if not ag else '<div class="scroll agree"><table style="min-width:0"><thead><tr><th>T527 vs PC FP32 (같은 모델)</th><th class="n">문장 수</th><th class="n">답이 토큰까지 완전히 같음</th><th class="n">앞에서부터 같은 토큰 수(평균)</th></tr></thead><tbody>'
         + "".join(f'<tr><td>{l}</td><td class="n">{n}</td><td class="n">{sm} ({sm / max(n, 1) * 100:.0f}%)</td><td class="n">{"—" if pr is None else f"{pr:.1f}"}</td></tr>' for l, n, sm, pr in ag) + "</tbody></table></div>")
ln = lambda m: "".join(f'<div class="bar"><span>{t}</span><div class="tr"><div class="fl t{i}" style="width:{cnt[m][t]/len(rows)*100:.1f}%"></div></div><span class="v">{cnt[m][t]}</span></div>' for i, t in enumerate(["수행형", "못 한다/안내", "일반 답변"]))  # noqa: E731
chips = "".join(f'<button type="button" class="chip" data-c="{html.escape(c)}">{esc(c)} {len(rs)}</button>' for c, rs in cats.items())

page = f'''<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>르엘 시나리오 응답 비교</title>
<meta name="claude:search" content="월패드 음성 에이전트 시나리오 220개 사용자 발화문에 대해 두 소형 언어모델(Qwen3.5-0.8B, Kanana-2-o-1.3B)이 실제로 낸 응답을 기대응답과 나란히 놓은 비교표입니다. 기능별로 묶여 있고 검색과 기능 필터로 찾아볼 수 있습니다.">
<link href="https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@600;800&family=Noto+Sans+KR:wght@400;600;800&display=swap" rel="stylesheet">
<style>
/* VOICE work: 테스트 결과 대조표, 신문 그래픽 데스크처럼 정돈
   IDEA QA 시험 성적표: 질문, 모범답안, 두 응시자 답안을 한 줄에
   PICTURE 응답 유형 집계 막대 + 전체 대조표가 본문
   COLOUR 연분홍 바탕, 먹색, 청록 = 수행형, 자주 = 못 한다/안내
   TYPE Libre Franklin 800 + Noto Sans KR
   LAYOUT 제목과 요약, 집계 두 칸, 아래 전폭 표 */
:root{{color-scheme:light dark;--bg:light-dark(#ffe3dc,#1c1512);--ink:light-dark(#1a1817,#f3e9e4);--mut:light-dark(#5b5350,#b9aaa4);--line:light-dark(#e9c2b8,#4a3a34);--card:light-dark(#fff3ef,#261c18);--teal:light-dark(#0d7680,#4fb3bc);--cla:light-dark(#990f3d,#e0607f);--tealbg:light-dark(#d4ecee,#173236);--clabg:light-dark(#f6d3dc,#3d1a24);--gr:light-dark(#8a7f7b,#8f817b)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Noto Sans KR",system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(24px,4vw,48px) max(4vw,16px)}}
.wrap{{max-width:1400px;margin:0 auto}}
h1{{font:800 clamp(28px,4vw,44px)/1.12 "Libre Franklin","Noto Sans KR",sans-serif;letter-spacing:-.02em;margin:0 0 12px;text-wrap:balance}}
h2{{font:800 22px/1.25 "Libre Franklin","Noto Sans KR",sans-serif;margin:0 0 10px}}
p{{margin:0 0 10px;max-width:80ch}}
.meta{{color:var(--mut);font-size:14px}}
.grid3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,19em),1fr));gap:22px 28px;margin-top:18px}}
.grid3 h2{{font-size:17px}}
.agree{{margin:16px 0;max-width:820px}}
.agree td.n,.agree th.n{{text-align:right;font-variant-numeric:tabular-nums}}
.coltog{{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}}
.two{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px;margin-top:18px}}
@media(max-width:760px){{.two{{grid-template-columns:minmax(0,1fr)}}}}
.bar{{display:grid;grid-template-columns:8em minmax(0,1fr) 3em;gap:10px;align-items:center;font-size:14px;margin:6px 0}}
.tr{{height:22px;background:var(--line);border-radius:4px;overflow:hidden}}.fl{{height:100%}}
.fl.t0{{background:var(--teal)}}.fl.t1{{background:var(--cla)}}.fl.t2{{background:var(--gr)}}
.v{{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}}
.note{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;font-size:15px;max-width:none}}
.tools{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:16px 0 10px}}
#q{{font:16px "Noto Sans KR",sans-serif;padding:10px 12px;border:1px solid var(--ink);border-radius:8px;background:var(--card);color:var(--ink);width:min(100%,22em);min-height:44px}}
.chips{{display:flex;gap:6px;overflow-x:auto;padding-bottom:6px}}
.chip{{flex:none;font:14px "Noto Sans KR",sans-serif;padding:8px 12px;min-height:40px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}}
.chip[aria-pressed=true]{{background:var(--ink);color:var(--bg);border-color:var(--ink)}}
.chip:focus-visible,#q:focus-visible{{outline:3px solid var(--teal);outline-offset:2px}}
.scroll{{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}}
.scroll.main{{overflow:auto;max-height:85vh;overscroll-behavior-x:contain}}
table{{border-collapse:separate;border-spacing:0;width:100%;min-width:980px;font-size:14px}}
.scroll.main table{{width:max-content;min-width:100%;table-layout:fixed}}
th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
thead th{{background:var(--bg);border-bottom:2px solid var(--ink);white-space:nowrap;position:sticky;top:0;z-index:2}}
.scroll.main thead th{{white-space:normal}}
td.n{{text-align:right;font-variant-numeric:tabular-nums;color:var(--mut)}}
td.e{{color:var(--mut)}}
/* 왼쪽 3열(번호·발화문·기대응답) 고정, 모델 답변 열만 가로 스크롤 */
.k1,.k2,.k3{{position:sticky;background:var(--card);z-index:1}}
thead .k1,thead .k2,thead .k3{{background:var(--bg);z-index:3}}
.k1{{left:0;width:52px;min-width:52px;max-width:52px}}
.k2{{left:52px;width:190px;min-width:190px;max-width:190px;font-weight:600}}
.k3{{left:242px;width:250px;min-width:250px;max-width:250px;border-right:2px solid var(--ink)}}
.scroll.main .ans,.scroll.main thead th.ah{{width:300px;min-width:300px;max-width:300px}}
@media(max-width:760px){{.k2{{width:120px;min-width:120px;max-width:120px}}.k3{{left:172px;width:150px;min-width:150px;max-width:150px}}.scroll.main .ans,.scroll.main thead th.ah{{width:240px;min-width:240px;max-width:240px}}}}
tr.ch th{{background:var(--tealbg);font-size:15px;border-bottom:1px solid var(--line)}}
tr.ch th .sl{{position:sticky;left:10px}}
tr.ch th span{{font-weight:400;color:var(--mut);margin-left:6px}}
.tg{{display:inline-block;font-size:12px;font-weight:600;padding:1px 7px;border-radius:999px;margin-right:6px;white-space:nowrap}}
.tg.t0{{background:var(--tealbg);color:var(--teal)}}.tg.t1{{background:var(--clabg);color:var(--cla)}}.tg.t2{{background:var(--line);color:var(--ink)}}
.cut{{color:var(--mut);font-size:12px}}
.tm{{display:block;font-size:12px;font-weight:400;color:var(--mut);font-variant-numeric:tabular-nums;margin-bottom:3px}}
#cnt{{color:var(--mut);font-size:14px}}
footer{{color:var(--mut);font-size:14px}}
</style></head><body>
<header class="band"><div class="wrap">
<p class="meta">르엘 Agent1.0 시나리오 (260707) · 사용자 발화문 {len(rows)}개 · 2026-12-11 테스트</p>
<h1>{HEAD}</h1>
{INTRO}
{AGREE}
<div class="grid3">{"".join(f'<div><h2>{t}</h2>{ln(k)}</div>' for k, t in COLS)}</div>
<p class="note" style="margin-top:14px"><b>응답 유형은 자동 분류</b>입니다(문구 규칙): "드릴게요/했습니다"처럼 요청을 수행하는 말투면 수행형, "할 수 없/어렵/제공하지 않" 등이 있으면 못 한다/안내, 나머지는 일반 답변. 참고용이며 사람이 판정한 정확도가 아닙니다. 조건: greedy, 최대 96토큰, Qwen은 thinking 끔, Kanana는 기본(no-think) 템플릿.</p>
</div></header>
<section class="band" style="padding-top:0"><div class="wrap">
<p class="note" style="margin:0 0 12px"><b>답변마다 붙은 시간</b> = 그 문장 하나를 처리한 전체 시간(입력 처리 + 생성, 모델 로드 제외). <b>TPS</b> = 생성 토큰 수 ÷ 그 전체 시간이라 입력 처리 시간까지 포함된 값입니다(보고서의 "생성 TPS"보다 낮게 나옴. 예: HCX 보드 생성 TPS 8.03, 여기서는 5.0). <b>보드</b> 열은 T527 실행기 로그, <b>PC GPU</b> 열은 PC(Docker, RTX 4070 Ti SUPER, FP32, TF32 끔)에서 같은 프롬프트로 다시 잰 값입니다. PC 시간은 보드 시간과 하드웨어가 달라 직접 비교용이 아닙니다.</p>
<div class="tools"><input id="q" type="search" placeholder="발화문·기대응답 검색" aria-label="검색"><span id="cnt"></span></div>
<div class="coltog" role="group" aria-label="열 보기">{"".join(f'<button type="button" class="chip ct" data-k="{k}" aria-pressed="true">{t}</button>' for k, t in COLS)}</div>
<div class="chips" role="group" aria-label="기능 필터"><button type="button" class="chip" data-c="" aria-pressed="true">전체 {len(rows)}</button>{chips}</div>
<div class="scroll main"><table>
<thead><tr><th class="k1">번호</th><th class="k2">사용자 발화문</th><th class="k3">기대응답</th>{"".join(f'<th class="ah c-{k}">{t}<br>{tsum(k)}</th>' for k, t in COLS)}</tr></thead>
{"".join(body)}
</table></div>
</div></section>
<footer class="band"><div class="wrap">원본: 260707_르엘_Agent1.0_시나리오.xlsx '시나리오' 시트(번호·세부 기능·사용자 발화문·AI기대응답). 응답 원문: t527-llm/M5_kanana/results/leel/(qwen|kanana).json. 보드(NPU) 응답은 보드용 C 실행기 완성 후 같은 문장으로 다시 측정 예정.</div></footer>
<script>
{{
const q=document.getElementById('q'),cnt=document.getElementById('cnt'),chips=[...document.querySelectorAll('.chips .chip')];
const st=document.createElement('style');document.head.appendChild(st);const hid=new Set();
document.querySelectorAll('.ct').forEach(b=>b.addEventListener('click',()=>{{const k=b.dataset.k;if(hid.has(k))hid.delete(k);else hid.add(k);b.setAttribute('aria-pressed',hid.has(k)?'false':'true');st.textContent=[...hid].map(x=>'.c-'+x+'{{display:none}}').join('')}}));
let cat='';
function apply(){{const s=q.value.trim().toLowerCase();let n=0;
 document.querySelectorAll('tbody.grp').forEach(g=>{{const okc=!cat||g.dataset.c===cat;let k=0;
  g.querySelectorAll('tr[data-s]').forEach(r=>{{const ok=okc&&(!s||r.dataset.s.includes(s)||r.textContent.toLowerCase().includes(s));r.hidden=!ok;if(ok)k++}});
  g.hidden=k===0;n+=k}});
 cnt.textContent=n+'문장 표시';}}
q.addEventListener('input',apply);
chips.forEach(c=>c.addEventListener('click',()=>{{cat=c.dataset.c;chips.forEach(x=>x.setAttribute('aria-pressed',x===c?'true':'false'));apply()}}));
apply();
}}
</script>
</body></html>'''
OUT.write_text(page)
print("wrote", OUT, {m: dict(c) for m, c in cnt.items()}, ag)
