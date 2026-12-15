"""EXPERIMENT_REPORT.md → EXPERIMENT_REPORT.html (표지 그래픽 + 본문 변환). 사용: python3 tools/build_report_html.py"""
import html
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
md = (ROOT / "EXPERIMENT_REPORT.md").read_text()
# 맨 위 제목과 메타 줄은 표지로 따로 그림
body_md = md.split("\n---\n", 1)[1]
body = markdown.markdown(body_md, extensions=["tables", "toc", "sane_lists"])
body = re.sub(r"<table>", '<div class="scroll"><table>', body).replace("</table>", "</table></div>")
secs = re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>', body)
NUM = re.compile(r"^[0-9]+\. ")
nav = "".join('<a href="#%s">%s</a>' % (i, html.escape(NUM.sub("", t))) for i, t in secs)

# 보드 실측 문장당 시간 (5장 종합 결과 표와 같은 값, 실행기 로그 220문장 평균)
bars = [("Kanana uint8, 시스템 프롬프트 없음", 39.3, "FP32와 같은 답 0/220"),
        ("Kanana m16 (MLP int16)", 22.7, "같은 답 90/220 · TF 92.5%"),
        ("Kanana uint8 + 시스템 프롬프트 v2", 11.8, "같은 답 45/220 · TF 86.9%"),
        ("Kanana 4토큰 + 추측 검증", 9.7, "같은 답 82/220 · TF 91.2%"),
        ("HCX 0.5B SFT, 4토큰 + 추측 검증", 2.98, "같은 답 194/220 · TF 99.3%")]
mx = max(b[1] for b in bars)
barh = "".join(
    f'<div class="br{" win" if i == len(bars) - 1 else ""}"><span class="bl">{n}</span>'
    f'<span class="bt"><span class="bf" style="width:{v / mx * 100:.1f}%"></span></span>'
    f'<span class="bv">{v:g}초</span><span class="bn">{note}</span></div>' for i, (n, v, note) in enumerate(bars))

steps = [("7/15", "조사·계획", "공개 사례 0건, 검증 사다리"), ("7/16", "SmolLM2", "Acuity 축 버그 → FP32 32/32"),
         ("7/20–8/11", "Qwen2.5 통 NB", "INT8 전용 확인, 오차 누적으로 한계"),
         ("12/11", "Qwen3.5 → Kanana", "층 단위 분할 + host fp32"),
         ("12/12–14", "Kanana 보드", "MLP int16, 4토큰 + 추측 검증"),
         ("12/14", "HCX 0.5B + SFT", "문장당 2.98초, TF 99.3%")]
steph = "".join(f'<li><b>{d}</b><span class="sn">{n}</span><span class="sd">{t}</span></li>' for d, n, t in steps)

page = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T527 LLM 실험 보고서</title>
<meta name="claude:search" content="Allwinner T527 NPU에 한국어 소형 LLM을 올린 실험 보고서입니다. 실험 설계, 모델 선정, 19개 실험의 가설·방법·결과·논의·결정, 종합 결과와 한계를 담았습니다. 맨 위에 구성별 문장당 시간 막대와 진행 단계가 있고, 아래는 표가 많은 긴 문서입니다. 연구 보고서, 실험 노트, 엔지니어링 리포트.">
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
<p class="meta">실험 보고서 · 2026-07-15 ~ 2026-12-15 · T527 데브킷 실측</p>
<h1>T527 NPU에서 한국어 LLM이 문장당 2.98초에 답한다: 0.5B 모델을 월패드 데이터로 미세조정한 구성</h1>
<p class="lede">모델 전체를 NB 하나로 만드는 방식은 오차가 쌓여 실패했습니다. 층 단위 분할, 부분 int16, 다토큰 일괄 처리와 추측 검증, 그리고 작은 모델 SFT까지 열아홉 번의 실험 끝에 나온 결론입니다.</p>
</div></header>
<section class="band hero"><div class="w">
<h2>르엘 220문장, 보드 실측 문장당 시간</h2>
<p class="sub">입력 처리와 생성을 합친 문장 하나의 평균 시간. 짧을수록 좋음.</p>
{barh}
<div class="figs"><div><b>8.03</b><span>생성 tok/s (목표 3)</span></div><div><b>99.3%</b><span>TF 일치율</span></div><div><b>194/220</b><span>PC FP32와 같은 답</span></div><div><b>0.59GB</b><span>NB 48개 총량</span></div></div>
</div></section>
<section class="band" style="padding-bottom:8px"><div class="w">
<ol class="steps">{steph}</ol>
</div></section>
<div class="band" style="padding-block:0"><div class="w"><nav class="scroll" aria-label="섹션">{nav}</nav></div></div>
<main class="band" style="padding-top:8px"><div class="w"><article>
{body}
</article></div></main>
<footer class="band"><div class="w">원문: t527-llm/EXPERIMENT_REPORT.md · 생성: tools/build_report_html.py · 르엘 답변별 결과와 시간은 「르엘 시나리오 응답 비교」 페이지.</div></footer>
</body></html>"""
(ROOT / "EXPERIMENT_REPORT.html").write_text(page)
print("wrote", ROOT / "EXPERIMENT_REPORT.html", len(page), "bytes", len(secs), "sections")
