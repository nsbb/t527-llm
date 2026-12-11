"""르엘 Agent1.0 시나리오 220문장 결과 → HTML 표 (M5_kanana/leel_test.html)."""
import html
import json
import re
from collections import Counter, OrderedDict
from pathlib import Path

R = Path("/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/results/leel")
OUT = Path("/home/nsbb/travail/claude/T527/t527-llm/M5_kanana/leel_test.html")
rows = json.load(open(R / "rows.json"))
K = {r["no"] + r["utt"]: r for r in json.load(open(R / "kanana.json"))}
Q = {r["no"] + r["utt"]: r for r in json.load(open(R / "qwen.json"))}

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


def cell(r):
    if r is None:
        return '<td class="ans miss">(결과 없음)</td>', "없음"
    a = r["answer"].strip()
    t = tag(a)
    tail = ' <span class="cut">…(96토큰에서 잘림)</span>' if r["truncated"] else ""
    return f'<td class="ans"><span class="tg t{["수행형","못 한다/안내","일반 답변"].index(t)}">{t}</span>{esc(a)}{tail}</td>', t


cats = OrderedDict()
for r in rows:
    cats.setdefault(re.sub(r"\s*\(\d+개\)", "", r["cat"]), []).append(r)

cnt = {"qwen": Counter(), "kanana": Counter()}
body = []
for c, rs in cats.items():
    trs = []
    for r in rs:
        key = r["no"] + r["utt"]
        qc, qt = cell(Q.get(key))
        kc, kt = cell(K.get(key))
        cnt["qwen"][qt] += 1
        cnt["kanana"][kt] += 1
        trs.append(f'<tr data-s="{html.escape((c + r["utt"] + r["exp"]).lower())}"><td class="n">{esc(r["no"])}</td>'
                   f'<td class="u">{esc(r["utt"])}</td><td class="e">{esc(r["exp"])}</td>{qc}{kc}</tr>')
    body.append(f'<tbody class="grp" data-c="{html.escape(c)}"><tr class="ch"><th colspan="5">{esc(c)} <span>{len(rs)}문장</span></th></tr>' + "".join(trs) + "</tbody>")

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
table{{border-collapse:collapse;width:100%;min-width:980px;font-size:14px}}
th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
thead th{{background:var(--bg);border-bottom:2px solid var(--ink);white-space:nowrap;position:sticky;top:0;z-index:1}}
td.n{{text-align:right;font-variant-numeric:tabular-nums;color:var(--mut);width:3.5em}}
td.u{{font-weight:600;width:15%}}td.e{{width:21%;color:var(--mut)}}td.ans{{width:30%}}
tr.ch th{{background:var(--tealbg);font-size:15px;border-bottom:1px solid var(--line)}}
tr.ch th span{{font-weight:400;color:var(--mut);margin-left:6px}}
.tg{{display:inline-block;font-size:12px;font-weight:600;padding:1px 7px;border-radius:999px;margin-right:6px;white-space:nowrap}}
.tg.t0{{background:var(--tealbg);color:var(--teal)}}.tg.t1{{background:var(--clabg);color:var(--cla)}}.tg.t2{{background:var(--line);color:var(--ink)}}
.cut{{color:var(--mut);font-size:12px}}
#cnt{{color:var(--mut);font-size:14px}}
footer{{color:var(--mut);font-size:14px}}
</style></head><body>
<header class="band"><div class="wrap">
<p class="meta">르엘 Agent1.0 시나리오 (260707) · 사용자 발화문 {len(rows)}개 · 2026-12-11 테스트</p>
<h1>두 모델 모두 기대응답처럼 답하지는 못한다. 다만 Kanana는 뜻을 알아듣고, Qwen은 뜻부터 틀리는 경우가 많다</h1>
<p>엑셀 '시나리오' 시트의 사용자 발화문 {len(rows)}개를 Qwen3.5-0.8B와 Kanana-2-o-1.3B 원본(FP32, PC)에 한 문장씩 넣고 응답을 받았습니다. 월패드 기기 상태·날씨·단지 정보 같은 <b>실제 데이터나 기기 연동, 역할 설명(시스템 프롬프트)을 전혀 주지 않은 상태</b>라서, 기대응답과 비교할 때는 "말투와 의도 이해"를 보는 용도입니다.</p>
<div class="two">
<div class="note"><b>Kanana-2-o-1.3B</b><br>요청의 뜻은 대부분 맞게 이해합니다. 기기나 실시간 데이터가 없으니 "직접 제어·확인할 수 없다", "지역/정류장을 알려 달라"처럼 답하거나 방법을 안내합니다. 가끔 근거 없이 "네, 주방 불 켜져 있습니다"라고 지어내는 경우가 있습니다.</div>
<div class="note"><b>Qwen3.5-0.8B</b><br>단어 뜻을 잘못 잡는 경우가 자주 보입니다: "유가 어때?" → 요가(Yoga) 설명, "네이버 종가" → "Naver Togo… 블로그의 종가", "지금 집 상태 어때?" → "저지른 상태입니다". 한국어 문장은 매끄럽지만 내용이 엉뚱합니다.</div>
</div>
<p class="note" style="margin-top:14px"><b>왜 기대응답과 다른가</b> — 기대응답은 월패드가 기기 상태, 날씨, 단지 정보를 조회해서 채운 문장입니다(예: "현재 주방 조명은 모두 꺼져 있습니다"). 이번 테스트는 그런 연동도, "너는 월패드 비서다" 같은 역할 설명도 없이 문장만 넣었습니다. 실제 서비스에서는 NLU/도구 호출(Kanana는 tool calling 지원)로 데이터를 넣어 주고 모델은 문장만 다듬는 구조가 필요합니다.</p>
<div class="two">
<div><h2>Qwen3.5-0.8B 응답 유형</h2>{ln("qwen")}</div>
<div><h2>Kanana-2-o-1.3B 응답 유형</h2>{ln("kanana")}</div>
</div>
<p class="note" style="margin-top:14px"><b>응답 유형은 자동 분류</b>입니다(문구 규칙): "드릴게요/했습니다"처럼 요청을 수행하는 말투면 수행형, "할 수 없/어렵/제공하지 않" 등이 있으면 못 한다/안내, 나머지는 일반 답변. 참고용이며 사람이 판정한 정확도가 아닙니다. 조건: greedy, 최대 96토큰, Qwen은 thinking 끔, Kanana는 기본(no-think) 템플릿.</p>
</div></header>
<section class="band" style="padding-top:0"><div class="wrap">
<div class="tools"><input id="q" type="search" placeholder="발화문·기대응답 검색" aria-label="검색"><span id="cnt"></span></div>
<div class="chips" role="group" aria-label="기능 필터"><button type="button" class="chip" data-c="" aria-pressed="true">전체 {len(rows)}</button>{chips}</div>
<div class="scroll"><table>
<thead><tr><th>번호</th><th>사용자 발화문</th><th>기대응답</th><th>Qwen3.5-0.8B 응답</th><th>Kanana-2-o-1.3B 응답</th></tr></thead>
{"".join(body)}
</table></div>
</div></section>
<footer class="band"><div class="wrap">원본: 260707_르엘_Agent1.0_시나리오.xlsx '시나리오' 시트(번호·세부 기능·사용자 발화문·AI기대응답). 응답 원문: t527-llm/M5_kanana/results/leel/(qwen|kanana).json. 보드(NPU) 응답은 보드용 C 실행기 완성 후 같은 문장으로 다시 측정 예정.</div></footer>
<script>
{{
const q=document.getElementById('q'),cnt=document.getElementById('cnt'),chips=[...document.querySelectorAll('.chip')];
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
print("wrote", OUT, {m: dict(c) for m, c in cnt.items()}, "missing qwen", sum(1 for r in rows if r["no"] + r["utt"] not in Q), "kanana", sum(1 for r in rows if r["no"] + r["utt"] not in K))
