import sys
from copy import deepcopy
sys.path.insert(0, '/home/nsbb/.claude/skills/hdc-ppt/scripts')
from clone_and_replace import extract_slides, replace_para, replace_image
from pptx import Presentation
from pptx.util import Inches
from PIL import Image

SLIM = '/home/nsbb/.claude/skills/hdc-ppt/assets/sample_slim.pptx'
OUT = 'T527_LLM_보고_20261217.pptx'
extract_slides(SLIM, OUT, [1, 2, 3, 4, 5, 6, 7])
prs = Presentation(OUT)
RID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'


def dup(idx):
    src = prs.slides[idx]
    new = prs.slides.add_slide(src.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    rmap = {}
    for rid, rel in src.part.rels.items():
        if "image" in rel.reltype:
            rmap[rid] = new.part.relate_to(rel.target_part, rel.reltype)
    for sh in src.shapes:
        el = deepcopy(sh._element)
        for node in el.iter():
            for k in list(node.attrib):
                if k.startswith(RID) and node.attrib[k] in rmap:
                    node.attrib[k] = rmap[node.attrib[k]]
        new.shapes._spTree.insert_element_before(el, "p:extLst")
    # each duplicated chart slide gets its own copy of the chart image part so replace_image doesn't touch the source
    return new


def own_image(slide, pic_i):
    from pptx.parts.image import ImagePart
    pics = [s for s in slide.shapes if s.shape_type == 13]
    pic = pics[pic_i]
    rid = pic._element.blip_rId
    old = slide.part.related_part(rid)
    part = ImagePart(prs.part.package.next_image_partname(old.partname.ext), old.content_type, prs.part.package, old.blob)
    slide.part.drop_rel(rid) if False else None
    new_rid = slide.part.relate_to(part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    pic._element.blipFill.blip.set(RID + "embed", new_rid)


def put_chart(slide, path):
    own_image(slide, 2)
    replace_image(slide, 2, path)
    pic = [s for s in slide.shapes if s.shape_type == 13][2]
    w, h = Image.open(path).size
    box_l, box_t, box_w, box_h = Inches(1.88), Inches(1.41), Inches(10.06), Inches(5.44)
    r = w / h
    if box_w / box_h < r:
        nw, nh = box_w, int(box_w / r)
    else:
        nw, nh = int(box_h * r), box_h
    pic.left, pic.top, pic.width, pic.height = box_l + (box_w - nw) // 2, box_t + (box_h - nh) // 2, nw, nh


def text(shape, i, s):
    replace_para(shape.text_frame.paragraphs[i], s)


def bullets(shape, sub, items):
    tf = shape.text_frame; ps = tf.paragraphs
    t_head, t_det = deepcopy(ps[1]._p), deepcopy(ps[2]._p)
    replace_para(ps[0], sub)
    for p in ps[1:]:
        p._p.getparent().remove(p._p)
    for lvl, s in items:
        el = deepcopy(t_head if lvl == 0 else t_det)
        tf._txBody.append(el)
        replace_para(tf.paragraphs[-1], s)


def chart_slide(slide, title, sub, tag, img):
    sh = list(slide.shapes)
    text(sh[3], 0, title); text(sh[4], 0, sub); text(sh[5], 0, tag); put_chart(slide, img)


S = prs.slides
# cover
sh = list(S[0].shapes)
text(sh[1], 0, "T527 온디바이스 한국어 LLM 진행 보고")
text(sh[2], 0, "'26.12.17")
# 2: overview (B)
sh = list(S[1].shapes)
text(sh[3], 0, "1. 개요 및 결론")
bullets(sh[4], "On-device Korean LLM response generation on a 2 TOPS NPU", [
    (0, "목표"),
    (1, "월패드(T527)에서 사용자 발화에 대한 자연스러운 한국어 응답 문장을 기기 안 LLM으로 생성 (기기 제어·툴 호출은 NLU 담당)"),
    (1, "성공 기준: 생성 3 TPS 이상, 한 문장 응답, 기존 STT 변환 파이프라인(ONNX → Acuity → NB) 재사용"),
    (0, "타겟 하드웨어"),
    (1, "Allwinner T527 · VeriSilicon VIP9000-NanoSI-Plus NPU 약 2 TOPS (8비트 정수 기본, int16은 3~5배 느림, FP 불가) · RAM 4GB, NB 총량 약 1.8GB 한계"),
    (0, "최종 구성"),
    (1, "HyperCLOVA X SEED 0.5B + 월패드 응답 SFT → 층별 NB 48개(ATT uint8 · MLP int16, 0.59GB) + 4토큰 일괄·추측 검증"),
    (1, "르엘 220문장 보드 실측: 문장당 2.98초 · 생성 8.0 TPS · FP32와 같은 답 194/220 · 규칙 점수 93/90/96%"),
    (0, "이번 주 검증에서 드러난 것"),
    (1, "월패드 데이터만 학습하면 일반상식 87% → 28% (질문을 '확인할 수 없습니다'로 거부하는 습관)"),
    (1, "상식 리플레이 SFT로 76%까지 회복 · 월패드 점수 유지(85% → 84%, 시드 2개 평균)"),
])
order_f = [(2, "2. 보드에서 LLM을 돌리는 방식", "층 단위 분할 + CPU·NPU 분업",
            "모델 전체를 NB 하나로 만들면 오차가 쌓여 실패(7/16~8/11) → 층마다 ATT·MLP NB, 민감한 계산(덧셈·정규화·lm_head)은 CPU fp32", "c1_pipeline.png"),
           (3, "3. 양자화 — 왜 MLP만 int16인가", "Mixed precision: ATT uint8 + MLP int16",
            "MLP 출력이 특정 토큰에서 ±600까지 튀어 uint8이 깨짐 · ATT까지 int16은 5배 느리고 메모리 한계 초과 → 튀는 곳만 int16", "c2_precision.png"),
           (4, "4. 속도 — 문장당 39초에서 3초로", "NPU 호출 횟수 줄이기 + 작은 모델",
            "통과당 시간은 NB 크기(메모리 대역폭 약 2.2GB/s)에 비례 · 4토큰 일괄+추측 검증으로 호출 수 절감 · 0.5B로 NB 0.59GB", "c3_speed.png"),
           (5, "5. 모델 선정 — 작은 모델 + 데이터", "후보 모델 PC FP32 비교와 SFT",
            "프롬프트만으로 규칙을 지키는 건 Kanana뿐 · HCX 0.5B는 SFT 2분(교사 Kanana 응답 2,277개, 르엘 근접 중복 제거)으로 93/90/96%", "c4_models.png")]
first = True
for idx, t, s, g, img in order_f:
    chart_slide(S[idx], t, s, g, img)
extra = [("6. 보드 충실도 검증", "보드 답 vs PC FP32 답",
          "TF는 오차가 쌓이지 않아 후하게 나옴 · 실사용 품질은 자유 생성 일치로 판단 · 상식 보존판(v6b)은 194 → 164로 낮아짐", "c5_fidelity.png"),
         ("7. 일반화 검증 — 망각과 상식 리플레이", "일반상식 97 + 새 시험셋 156",
          "월패드만 학습하면 상식 질문까지 거부 · 원본 HCX 자신의 답 733개를 섞어 상식 28% → 76%, 월패드는 85% → 84% (시드 2개 평균)", "c6_general.png"),
         ("8. 시험용 대화 앱 (보드 APK)", "모델 7개 · 답마다 TTFT·TPS·총 시간",
          "보드에서 직접 대화하며 확인 · 정상: 제어·조회 응답 2~4초 · 문제: '고마워' 반복 붕괴, '로봇청소기' 거짓 처리 (v4 화면)", "/home/nsbb/travail/claude/T527/t527-llm/M7_chat_app/screenshot_hcx.png")]
new_slides = []
for t, s, g, img in extra:
    ns = dup(2)
    chart_slide(ns, t, s, g, img)
    new_slides.append(ns)
# closing (B) = original slide 7 (index 6)
sh = list(S[6].shapes)
text(sh[3], 0, "9. 한계 · 다음 계획 · 결정 필요")
bullets(sh[4], "검증 한계를 먼저 밝히고, 남은 작업과 결정 사항", [
    (0, "검증 한계"),
    (1, "르엘 220은 양자화·SFT 버전 선택에 써서 사실상 개발셋 → 새 시험셋 156·일반상식 97 추가, 둘 다 PC 측정만"),
    (1, "규칙(정규식) 채점 · 사람 판정 없음 · 학습 시드 차이만으로 ±2~5문장 흔들림 → 앞으로 시드 2~3개 평균으로 비교"),
    (0, "남은 품질 문제"),
    (1, "산수 불가(SFT로 안 고쳐짐) · 월패드 기기 상태 지어내기 사례 · 미지원 기기 거짓 처리 · 위급 안내 부족(1/5)"),
    (0, "다음 계획"),
    (1, "① LoRA 학습(원본 가중치 고정)으로 망각 비교  ② 보드에서 일반상식·새 시험셋 측정  ③ 사람 판정 30~50문장  ④ STT와 메모리 공존(약 150MB) · 실제 월패드 시험"),
    (0, "결정 필요"),
    (1, "월패드 전용(v4) vs 상식 보존(v6 계열) · 모델 두 개 분기(SFT + 원본, NB 1.18GB) 검토 여부"),
    (1, "라이선스: HCX 파생은 'HyperCLOVA X' 표기·조건, Kanana 출력 학습분 조건 → 타 팀과 협의"),
])
# reorder: cover, 2, F(3..6), new F x3, closing
lst = prs.slides._sldIdLst; ids = list(lst)
want = [ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[7], ids[8], ids[9], ids[6]]
for e in ids:
    lst.remove(e)
for e in want:
    lst.append(e)
prs.save(OUT)
print("saved", OUT, len(prs.slides))
