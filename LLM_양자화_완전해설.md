# LLM 양자화 완전 해설: 한국어 소형 LLM을 T527 NPU에 올리기까지

작성 2026-12-17 · 대상: LLM도 양자화도 처음 보는 사람 · 근거: 저장소 `t527-llm`의 실험 기록(EXPERIMENT_REPORT E1~E26), 스크립트, 보드 실측 로그

---

## 0. 한 장 요약

**하고 싶은 것:** 월패드(T527 칩)에서 인터넷 없이 한국어 LLM이 답 문장을 만들게 하는 것입니다. 예를 들어 사용자가 "거실 조명 켜 줘"라고 하면 "거실 조명을 켜 드렸습니다."를 보드 안에서 만듭니다.

**문제:** T527의 NPU(인공지능 전용 계산기)는 **8비트 정수 계산만 빠릅니다**. 그런데 LLM 원본은 32비트 실수(fp32)로 되어 있습니다. 실수를 정수로 바꾸는 것을 **양자화**라고 합니다. 양자화를 하면 숫자가 조금씩 뭉개지고, LLM은 그 오차에 특히 약합니다.

**결론부터:**

<figure>
<svg role="img" aria-label="모델을 통째로 NB 하나로 바꾸면 오차가 24층을 지나며 쌓여 실패하고, 층마다 어텐션 NB와 MLP NB로 자르고 사이 계산을 CPU fp32로 하면 오차가 층마다 끊긴다" viewBox="0 0 960 360" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<text x="20" y="28" fill="currentColor" stroke="none" font-size="15" font-weight="700">① 7~8월: 통짜 NB 하나 (실패)</text>
<rect x="20" y="44" width="80" height="44" rx="6"/><text x="60" y="71" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">토큰</text>
<line x1="100" y1="66" x2="140" y2="66" marker-end="url(#a0)"/>
<rect x="140" y="40" width="560" height="52" rx="6" style="stroke:#c62828"/>
<text x="420" y="62" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">NB 하나 = 임베딩 + 24층 + lm_head, 전부 uint8</text>
<text x="420" y="82" text-anchor="middle" style="fill:#c62828" stroke="none" font-size="12">층마다 생긴 작은 오차가 다음 층 입력이 되어 계속 커짐</text>
<line x1="700" y1="66" x2="740" y2="66" marker-end="url(#a0)"/>
<rect x="740" y="44" width="200" height="44" rx="6" style="stroke:#c62828"/><text x="840" y="71" text-anchor="middle" style="fill:#c62828" stroke="none" font-size="13">엉뚱한 토큰 (0/32 일치)</text>
<text x="20" y="140" fill="currentColor" stroke="none" font-size="15" font-weight="700">② 12월: 층마다 잘라서 NPU와 CPU가 번갈아 계산 (성공)</text>
<rect x="20" y="160" width="80" height="44" rx="6"/><text x="60" y="187" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">토큰</text>
<line x1="100" y1="182" x2="130" y2="182" marker-end="url(#a0)"/>
<rect x="130" y="160" width="90" height="44" rx="6" stroke-dasharray="4 3"/><text x="175" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">CPU fp32</text><text x="175" y="196" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">임베딩·Norm</text>
<line x1="220" y1="182" x2="245" y2="182" marker-end="url(#a0)"/>
<rect x="245" y="160" width="100" height="44" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="295" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">NPU 어텐션</text><text x="295" y="196" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">uint8</text>
<line x1="345" y1="182" x2="370" y2="182" marker-end="url(#a0)"/>
<rect x="370" y="160" width="90" height="44" rx="6" stroke-dasharray="4 3"/><text x="415" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">CPU fp32</text><text x="415" y="196" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">덧셈·Norm</text>
<line x1="460" y1="182" x2="485" y2="182" marker-end="url(#a0)"/>
<rect x="485" y="160" width="100" height="44" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="535" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">NPU MLP</text><text x="535" y="196" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">int16</text>
<line x1="585" y1="182" x2="610" y2="182" marker-end="url(#a0)"/>
<rect x="610" y="160" width="90" height="44" rx="6" stroke-dasharray="4 3"/><text x="655" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">CPU fp32</text><text x="655" y="196" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">덧셈</text>
<line x1="700" y1="182" x2="740" y2="182" marker-end="url(#a0)"/>
<rect x="740" y="160" width="200" height="44" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="840" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">CPU lm_head → 다음 토큰</text><text x="840" y="196" text-anchor="middle" style="fill:#00a862" stroke="none" font-size="11">PC 원본과 99.3% 일치</text>
<path d="M190 214 C 190 250, 650 250, 650 214" stroke-dasharray="3 4"/>
<text x="420" y="262" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">이 묶음(어텐션 + MLP)을 층 수만큼 반복: HCX 24번, Kanana 32번</text>
<text x="20" y="310" fill="currentColor" stroke="none" font-size="13">실선 초록 = NPU에서 정수로 계산 · 점선 = CPU에서 fp32 실수로 계산</text>
<text x="20" y="334" fill="currentColor" stroke="none" font-size="13">오차가 큰 계산(덧셈, 정규화, 어휘 점수)은 정수로 바꾸지 않아서, 층마다 생긴 오차가 다음 층으로 덜 번진다</text>
</svg>
<figcaption>그림 0-1. 통짜 NB(위)는 실패했고, 층 단위 분할(아래)은 성공했다. 아래 방식이 지금 보드에서 쓰는 구조다.</figcaption>
</figure>

| 질문 | 짧은 답 | 자세한 곳 |
|---|---|---|
| 통짜로 ONNX → NB 하면 왜 안 됐나 | ① Acuity 도구 버그(정규화 축이 틀어짐), ② NPU는 8비트만 빠르고 실수는 7초/토큰, ③ 8비트 오차가 24층을 지나며 쌓임, ④ 어휘 점수(lm_head)처럼 범위가 넓은 값이 8비트에 안 담김. 7가지 보정을 다 해 봐도 여러 토큰을 생성하면 문맥을 잃었습니다. | 2장 |
| 나누는 아이디어는 어디서 | **VeriSilicon(T527 NPU 설계사) GitHub `acuity-models`의 `qwen2.5_7b_decode.json`.** 이 파일을 보기 전(7~8월)에는 통짜 NB 하나로 했고 실패했습니다. 12/11에 이 파일에서 "디코더 블록 하나 = NB 하나, KV 캐시는 밖에서 입력"인 구조를 보고 블록 단위로 바꿨습니다. 블록을 다시 어텐션/MLP로 쪼개고 residual을 CPU로 뺀 것은 우리 진단(가짜 양자화)으로 덧붙였습니다. | 3장 |
| 어떻게, 무엇으로 나눴나 | 층마다 **어텐션 NB 1개 + MLP NB 1개**. 나누는 도구는 따로 없고, PyTorch 가중치를 읽어 ONNX 그래프를 **직접 짜는 파이썬 스크립트**(`make_board.py`)로 만들었습니다. | 4장 |
| 왜 그 자리에서 나눴나 | 층과 층 사이를 흐르는 값(residual)이 ±47까지 튀는데 보통 값은 0.5 정도라서 8비트에 담으면 뭉개집니다. 그 값이 지나가는 덧셈과 정규화를 CPU 실수 계산으로 빼면, NPU에는 범위가 고른 값만 들어갑니다. | 4.2 |
| 무엇을 어떻게 보존했나 | ① 덧셈·정규화·임베딩·어휘 점수는 CPU fp32, ② MLP는 int16(값이 ±600까지 튐), ③ 학습 데이터에서 뽑은 보정 입력(calib) 168~363개, ④ 매번 같은 앞부분 토큰의 K/V를 PC에서 fp32로 미리 계산, ⑤ 마지막 후보 8개는 fp16으로 다시 채점 | 5장 |
| NB로 어떻게 바꿨나 | Acuity 6.12 `pegasus import → quantize → export` 를 블록 48개(Kanana 64개)마다 실행. 어텐션 `asymmetric_affine uint8 kl_divergence`, MLP `dynamic_fixed_point int16 kl_divergence` | 6장 |
| 결과 | HCX 0.5B 파인튜닝: 다음 토큰 일치 99.3%, PC와 토큰까지 같은 답 194/220, 생성 7.2 TPS, "거실 조명을 켜 드렸습니다." 총 2.05초 | 8장 |

**이 문서 읽는 순서:** 1장(기초지식)을 먼저 읽으면 나머지가 다 이해됩니다. 이미 아는 사람은 2장부터 읽어도 됩니다. 9장은 처음부터 다시 만드는 체크리스트입니다.

---

## 1. 기초지식: 이 문서를 읽는 데 필요한 것 전부

### 1.1 LLM은 무엇을 계산하나: "다음 토큰 하나 맞히기"의 반복

LLM(Large Language Model, 대규모 언어 모델)은 **지금까지의 글을 보고 다음에 올 글자 조각 하나를 고르는 계산**을 반복합니다. 문장 하나를 한 번에 만드는 것이 아니라, 한 조각씩 이어 붙입니다.

**토큰(token):** 모델이 다루는 글자 조각입니다. 단어보다 작을 수도, 클 수도 있습니다. 예를 들어 HCX 토크나이저는 "거실 조명을 켜 드렸습니다."를 끝 토큰 포함 9개로 자릅니다(아래 예시). 같은 문장을 Qwen은 14개, Kanana는 7개로 자릅니다. 토크나이저(tokenizer)는 글을 토큰 번호 목록으로 바꾸는 프로그램이고, 모델마다 다릅니다.

**어휘(vocabulary):** 모델이 아는 토큰 전체 목록입니다. HCX는 110,592개, Qwen2.5는 151,936개, Kanana는 128,263개입니다.

예시로 "거실 조명 켜 줘"에 답하는 과정을 보면 (HCX 토크나이저로 실제로 자른 결과):

```
입력 14토큰:  <|im_start|> | user | ⏎ | 거 | 실 | ␣조명 | ␣켜 | (줘의 앞 바이트) | (줘의 뒤 바이트) | <|im_end|> | ⏎ | <|im_start|> | assistant | ⏎
1회차: 모델 계산 → 다음 토큰 = "거"
2회차: (입력 + "거") → "실"
3회차: (입력 + "거실") → "␣조"
4회차: → "명을"
5회차: → "␣켜"
6회차: → "␣드"
7회차: → "렸습니다"
8회차: → "."
9회차: → <|im_end|>  (끝 표시 토큰, EOS) → 멈춤
```

- ⏎는 줄바꿈 토큰, ␣는 앞에 공백이 붙은 토큰이라는 표시입니다.
- "줘"처럼 드문 글자는 글자 하나가 바이트 토큰 2개로 쪼개지기도 합니다.
- "거실"이 한 토큰이 아니라 "거" + "실"인 것처럼, 토큰 경계는 사람이 생각하는 단어 경계와 다릅니다.

`<|im_start|>`, `<|im_end|>` 같은 것은 **채팅 형식(chat template)** 토큰입니다. "여기서부터 사용자 말", "여기서부터 모델 답"을 표시합니다. 모델은 학습할 때 이 형식을 봤기 때문에, 형식이 다르면 엉뚱하게 답합니다.

**greedy 디코딩:** 매번 점수가 가장 높은 토큰 하나를 고르는 방식입니다(argmax). 무작위성이 없어서 같은 입력이면 항상 같은 답이 나옵니다. 우리는 이 방식만 씁니다. 그래야 "보드 답이 PC 답과 같은가"를 비교할 수 있습니다.

### 1.2 한 토큰이 모델 안에서 지나가는 길

<figure>
<svg role="img" aria-label="토큰 번호가 임베딩 표에서 벡터가 되고, 층 N개를 차례로 지난 뒤, 최종 정규화와 lm_head를 거쳐 어휘 전체의 점수가 되고, 가장 높은 점수의 토큰이 다음 토큰이 된다" viewBox="0 0 960 250" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="10" y="80" width="100" height="56" rx="6"/><text x="60" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">토큰 번호</text><text x="60" y="122" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">예: 12345</text>
<line x1="110" y1="108" x2="140" y2="108" marker-end="url(#a1)"/>
<rect x="140" y="80" width="120" height="56" rx="6"/><text x="200" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">임베딩 표</text><text x="200" y="122" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">12345번째 줄 꺼냄</text>
<line x1="260" y1="108" x2="290" y2="108" marker-end="url(#a1)"/>
<text x="275" y="70" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">x: 숫자 1024개</text>
<rect x="290" y="60" width="90" height="96" rx="6"/><text x="335" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">층 0</text><text x="335" y="122" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">어텐션+MLP</text>
<line x1="380" y1="108" x2="405" y2="108" marker-end="url(#a1)"/>
<rect x="405" y="60" width="90" height="96" rx="6"/><text x="450" y="112" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">층 1</text>
<line x1="495" y1="108" x2="520" y2="108" marker-end="url(#a1)"/>
<text x="545" y="113" text-anchor="middle" fill="currentColor" stroke="none" font-size="16">…</text>
<line x1="565" y1="108" x2="590" y2="108" marker-end="url(#a1)"/>
<rect x="590" y="60" width="90" height="96" rx="6"/><text x="635" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">층 23</text><text x="635" y="122" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(HCX 24층)</text>
<line x1="680" y1="108" x2="705" y2="108" marker-end="url(#a1)"/>
<rect x="705" y="80" width="110" height="56" rx="6"/><text x="760" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">RMSNorm</text><text x="760" y="122" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">+ lm_head</text>
<line x1="815" y1="108" x2="845" y2="108" marker-end="url(#a1)"/>
<rect x="845" y="80" width="105" height="56" rx="6"/><text x="897" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">점수 110,592개</text><text x="897" y="122" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">최댓값 = 다음 토큰</text>
<text x="480" y="200" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">모든 층의 입력·출력 모양은 같다: 토큰 하나당 숫자 1024개(HCX) · 이 1024개 묶음을 "hidden" 또는 "residual stream"이라고 부른다</text>
</svg>
<figcaption>그림 1-1. 토큰 하나가 다음 토큰 점수가 되기까지. 층의 내부는 그림 1-2에서 본다.</figcaption>
</figure>

1. **임베딩(embedding):** 토큰 번호를 숫자 벡터로 바꿉니다. 실제로는 큰 표(어휘 수 × 1024)에서 해당 줄을 꺼내는 것뿐입니다. HCX 임베딩 표는 110,592 × 1024 = 약 1억 1천만 개 숫자입니다.
2. **층(layer, decoder block)을 N번 통과:** 각 층은 벡터를 조금씩 고쳐 씁니다. "이 단어 앞에 뭐가 있었지?"(어텐션)와 "이 정보로 뭘 알 수 있지?"(MLP)를 번갈아 합니다.
3. **최종 RMSNorm + lm_head:** 마지막 벡터를 어휘 전체(110,592개) 각각과 곱해 점수를 냅니다. 이 점수를 **logits**라고 합니다. lm_head(language model head)는 1024 × 110,592 행렬 곱입니다. 우리가 쓰는 세 모델은 모두 **임베딩 표를 lm_head로 그대로 다시 씁니다**(tied embedding).
4. **argmax:** 점수가 가장 높은 토큰을 고릅니다. 확률로 바꾸는 softmax는 고르는 데 필요 없어서 하지 않습니다(가장 큰 값은 softmax 전후가 같습니다).

**우리가 쓴 모델 세 개의 크기 (config.json에서 확인)**

| | HCX SEED 0.5B | Qwen2.5 0.5B | Kanana-2-o 1.3B |
|---|---|---|---|
| 층 수 (NL) | 24 | 24 | 32 |
| hidden 크기 (D) | 1024 | 896 | 1280 |
| MLP 중간 크기 | 4096 | 4864 | 5760 |
| 어텐션 머리 수 Q / KV | 16 / 8 | 14 / 2 | 32 / 8 |
| 머리 하나 크기 (head_dim) | 128 | 64 | 128 |
| 어휘 | 110,592 | 151,936 | 128,263 |
| RoPE theta | 500,000 | 1,000,000 | 10,000 |
| 임베딩 = lm_head 공유 | 예 | 예 | 예 |
| 보드 NB 개수 | 48 | 48 | 64 |

### 1.3 층 하나의 내부: 우리가 나눈 자리가 어디인지 보이는 그림

<figure>
<svg role="img" aria-label="층 하나는 입력 x에 RMSNorm, 어텐션을 거친 값을 더하고, 다시 RMSNorm, MLP를 거친 값을 더하는 구조다. 우리는 RMSNorm과 덧셈을 CPU에, 어텐션과 MLP를 각각 NPU NB에 두었다" viewBox="0 0 960 330" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<line x1="20" y1="70" x2="930" y2="70" stroke-width="3" marker-end="url(#a2)"/>
<text x="20" y="56" fill="currentColor" stroke="none" font-size="13" font-weight="700">x (residual stream, fp32)</text>
<text x="930" y="56" text-anchor="end" fill="currentColor" stroke="none" font-size="13" font-weight="700">다음 층으로</text>
<circle cx="450" cy="70" r="14" style="fill:var(--bg,#fff)"/><text x="450" y="75" text-anchor="middle" fill="currentColor" stroke="none" font-size="16">+</text>
<circle cx="840" cy="70" r="14" style="fill:var(--bg,#fff)"/><text x="840" y="75" text-anchor="middle" fill="currentColor" stroke="none" font-size="16">+</text>
<line x1="90" y1="70" x2="90" y2="150"/><line x1="90" y1="150" x2="120" y2="150" marker-end="url(#a2)"/>
<rect x="120" y="128" width="90" height="44" rx="6" stroke-dasharray="4 3"/><text x="165" y="155" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">RMSNorm</text>
<line x1="210" y1="150" x2="240" y2="150" marker-end="url(#a2)"/>
<rect x="240" y="110" width="170" height="80" rx="6" style="stroke:#00a862;stroke-width:2"/>
<text x="325" y="138" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">어텐션 (ATT NB)</text>
<text x="325" y="158" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">q·k·v 곱, RoPE, softmax,</text>
<text x="325" y="174" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">o 곱 · uint8</text>
<line x1="410" y1="150" x2="450" y2="150"/><line x1="450" y1="150" x2="450" y2="86" marker-end="url(#a2)"/>
<line x1="490" y1="70" x2="490" y2="150"/><line x1="490" y1="150" x2="520" y2="150" marker-end="url(#a2)"/>
<rect x="520" y="128" width="90" height="44" rx="6" stroke-dasharray="4 3"/><text x="565" y="155" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">RMSNorm</text>
<line x1="610" y1="150" x2="640" y2="150" marker-end="url(#a2)"/>
<rect x="640" y="110" width="160" height="80" rx="6" style="stroke:#00a862;stroke-width:2"/>
<text x="720" y="138" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">MLP (MLP NB)</text>
<text x="720" y="158" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">gate·up 곱, SiLU,</text>
<text x="720" y="174" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">down 곱 · int16</text>
<line x1="800" y1="150" x2="840" y2="150"/><line x1="840" y1="150" x2="840" y2="86" marker-end="url(#a2)"/>
<rect x="240" y="226" width="170" height="40" rx="6"/><text x="325" y="251" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">KV 캐시 (앞 토큰들의 k, v)</text>
<line x1="325" y1="226" x2="325" y2="192" marker-end="url(#a2)"/>
<text x="20" y="300" fill="currentColor" stroke="none" font-size="12">점선 상자와 굵은 가로줄(덧셈 ⊕) = CPU에서 fp32 · 초록 상자 = NPU NB · 한 층 = NPU 호출 2번</text>
<text x="20" y="320" fill="currentColor" stroke="none" font-size="12">통짜 NB는 이 그림 전체(× 24층)를 정수로 계산했다. 분할 NB는 초록 상자 두 개만 정수로 계산한다.</text>
</svg>
<figcaption>그림 1-2. 층 하나의 구조(pre-norm decoder block). 초록 상자 두 개가 우리가 NB로 만든 단위이고, 나머지는 CPU가 실수로 계산한다.</figcaption>
</figure>

층 하나는 수식으로 이렇게 씁니다. x는 그 층에 들어온 벡터(토큰마다 숫자 1024개)입니다.

```
x1 = x  + Attention( RMSNorm(x ; w_in) )      ← 1단계: 어텐션 결과를 더함
y  = x1 + MLP( RMSNorm(x1 ; w_post) )         ← 2단계: MLP 결과를 더함
```

"원래 값에 고친 만큼을 더한다"는 구조를 **residual(잔차) 연결**이라고 하고, 층 사이를 계속 흐르는 x를 **residual stream**이라고 합니다. 이 값은 층을 지날수록 계속 더해지기만 해서 **크기가 점점 커지고, 특정 칸은 아주 크게 튑니다**(Kanana 3층에서 ±47, 보통 값은 0.5). 이 사실이 4장의 "어디서 자를까"의 핵심 근거입니다.

#### RMSNorm (정규화)

벡터의 크기를 1 근처로 맞추는 계산입니다. 크기가 들쭉날쭉한 값을 다음 계산에 넣기 전에 고르게 만듭니다.

```
RMSNorm(x)_i = w_i × x_i / sqrt( (x_1² + x_2² + … + x_D²) / D + ε )
```

- 분모는 "제곱의 평균의 제곱근"(Root Mean Square)입니다. ε(엡실론)은 0으로 나누지 않게 넣는 아주 작은 수(1e-5 또는 1e-6)입니다.
- w는 학습된 칸별 배율입니다.
- **예시:** x = [3, −4, 0, 0] 이면 제곱 평균 = (9+16+0+0)/4 = 6.25, 제곱근 = 2.5 → [1.2, −1.6, 0, 0] (w=1일 때).
- 정수로 하기 까다로운 이유: 제곱하면 큰 값은 훨씬 더 커지고(47² = 2209), 평균을 낸 뒤 나눗셈과 제곱근이 이어집니다. 8비트로 이걸 하면 큰 칸이 범위를 다 차지해서 작은 칸이 0이 됩니다. **그래서 CPU에 남겼습니다.**

#### 어텐션 (attention)

"지금 토큰이 앞의 어떤 토큰을 참고할지"를 계산합니다.

1. 정규화된 입력 h를 세 행렬에 곱해 **q(query, 질문)**, **k(key, 색인)**, **v(value, 내용)** 를 만듭니다.
   - `q = h × Wq`, `k = h × Wk`, `v = h × Wv`
2. **RoPE(Rotary Position Embedding, 회전 위치 인코딩):** q와 k에 "몇 번째 토큰인지"를 넣습니다. 숫자 두 개씩 짝지어 위치 p에 비례하는 각도만큼 회전시킵니다.
   ```
   [a', b'] = [a·cos(p·θ_i) − b·sin(p·θ_i),  b·cos(p·θ_i) + a·sin(p·θ_i)]
   θ_i = theta^(−2i / head_dim)      (theta: HCX 500,000, Qwen 1,000,000, Kanana 10,000)
   ```
   cos·sin 값은 위치마다 정해져 있으므로, 우리는 **CPU에서 표로 미리 계산해 NB 입력으로 넣었습니다**(NB 안에서 cos을 계산하지 않음. Acuity에서 Cos 연산이 안 돼서 이기도 합니다, 2.1).
3. **점수:** 지금 토큰의 q와 앞 토큰들 k의 내적을 구하고 √head_dim으로 나눕니다. `score_j = q · k_j / √128`
4. **마스크(mask):** 아직 안 나온 미래 토큰과 비어 있는 칸은 점수에 큰 음수(−30 이하)를 더해 무시하게 합니다. 이것을 **causal mask**라고 합니다.
5. **softmax:** 점수를 합이 1인 비율로 바꿉니다. `w_j = e^(score_j) / Σ e^(score)`
6. **가중합:** `out = Σ w_j × v_j`, 그리고 출력 행렬 Wo를 곱합니다.
7. **여러 머리(multi-head):** 위 계산을 머리 16개(HCX)가 따로 합니다. 각 머리는 다른 관계(문법, 지시 대상 등)를 봅니다. **GQA(Grouped Query Attention)**: k·v 머리는 8개뿐이고, q 머리 2개가 k·v 머리 1개를 나눠 씁니다. 메모리를 아끼는 방법입니다.

#### KV 캐시

새 토큰을 하나 만들 때마다 앞 토큰들의 k, v가 필요합니다. 매번 처음부터 다시 계산하면 낭비라서, **한 번 계산한 k, v를 저장해 두고 다시 씁니다**. 이것이 KV 캐시입니다.

- 크기 = 2(k와 v) × 층 수 × KV 머리 수 × 문맥 길이 × head_dim
- HCX, 문맥 128: 2 × 24 × 8 × 128 × 128 = 약 630만 개 숫자
- 우리 보드 실행기는 KV 캐시를 **어텐션 NB의 입력 버퍼 안에 직접** 둡니다(7장). 따로 복사하지 않습니다.

#### MLP (feed-forward, SwiGLU)

토큰마다 따로 하는 큰 행렬 곱 세 번입니다. 모델 가중치의 약 2/3가 여기 있습니다.

```
MLP(h) = W_down × ( SiLU(W_gate × h)  ⊙  (W_up × h) )
SiLU(z) = z × sigmoid(z) = z / (1 + e^(−z))
```

- ⊙는 칸별 곱셈입니다. 1024 → 4096으로 넓혔다가 다시 1024로 줄입니다(HCX).
- **SiLU 예시:** SiLU(2) = 2 × 0.881 = 1.76, SiLU(−2) = −2 × 0.119 = −0.24
- gate와 up을 곱하기 때문에, 두 값이 동시에 크면 결과가 **제곱처럼 커집니다**. 특정 토큰(공백, 마침표, 숫자)에서 MLP 출력이 ±600까지 튀는 **massive activation**이 생기는 곳이 여기입니다(1.6).

**층 하나의 가중치 수 (HCX):** 어텐션 q 1024×2048 + k 1024×1024 + v 1024×1024 + o 2048×1024 ≈ 630만, MLP 3 × 1024×4096 ≈ 1,260만. 층당 약 1,890만, 24층이면 약 4.5억 개입니다. 여기에 임베딩 1.1억 개를 더하면 약 5.7억 개, 그래서 "0.5B"입니다.

### 1.4 prefill과 decode, TTFT와 TPS

답을 만드는 과정은 두 구간으로 나뉩니다.

- **prefill(입력 처리):** 질문 토큰 전체(약 14개)를 한꺼번에 모델에 넣어 KV 캐시를 채우고, 첫 답 토큰을 고릅니다. 여기 걸리는 시간이 **TTFT(Time To First Token, 첫 토큰까지 시간)** 입니다.
- **decode(생성):** 답 토큰을 하나씩 만듭니다. 초당 몇 토큰을 만드는지가 **생성 TPS(Tokens Per Second)** 입니다.
  - 우리 계산식: `생성 TPS = (답 토큰 수 − 1) ÷ (총 시간 − TTFT)` (첫 토큰은 TTFT에 포함되므로 뺌)
- **예시 (HCX 파인튜닝 v4, 보드 실측):** "거실 조명 켜 줘" → "거실 조명을 켜 드렸습니다." TTFT 0.84초, 총 2.05초, 생성 6.6 TPS.
- 토크나이저마다 토큰 크기가 달라서, 모델끼리 TPS만 비교하면 안 됩니다. 같은 문장이 HCX 9토큰, Qwen 14토큰입니다.

### 1.5 양자화: 실수를 정수로 바꾸는 법

#### 왜 하나

- 원래 모델의 숫자는 **fp32**(32비트 부동소수점 실수)입니다. 숫자 하나에 4바이트입니다.
- T527 NPU는 **8비트 정수(int8/uint8) 계산이 기본 속도**입니다. int16은 되지만 느리고(층당 3~5배), 실수 계산은 사실상 못 합니다(fp32 NB를 돌려 보니 토큰 하나에 7.28초, 2.2절).
- 그래서 NPU에서 돌리려면 숫자를 정수로 바꿔야 합니다. 이것이 **양자화(quantization)** 입니다. 메모리도 4분의 1(uint8) 또는 절반(int16)으로 줄어듭니다.
- **PTQ(Post-Training Quantization):** 다 학습된 모델을 그대로 두고 숫자만 바꾸는 방식입니다. 우리가 한 것은 전부 PTQ입니다. 학습 중에 양자화를 흉내 내는 QAT(Quantization-Aware Training)는 하지 않았습니다.
- **W8A8:** 가중치(Weight)와 중간값(Activation) 둘 다 8비트라는 뜻입니다. 가중치만 줄이는 W4A16 같은 방식은 계산을 실수로 해야 해서 이 NPU에서는 이득이 없습니다.

#### uint8 asymmetric affine (어텐션 NB에 쓴 방식)

텐서(숫자 묶음) 하나마다 **scale(눈금 간격)** 과 **zero point(0이 놓이는 정수 위치)** 두 숫자를 정합니다.

```
양자화:   q = clamp( round(x / scale) + zp , 0, 255 )
복원:     x ≈ (q − zp) × scale
scale = (max − min) / 255
zp    = round(−min / scale)
```

**예시 1 (범위가 고른 텐서):** 값이 −2.0 ~ +6.0 사이

- scale = 8.0 / 255 = 0.03137, zp = round(2.0 / 0.03137) = 64
- 1.0 → round(1.0 / 0.03137) + 64 = 32 + 64 = 96 → 복원 (96 − 64) × 0.03137 = 1.004 (오차 0.004)
- 0.5 → 16 + 64 = 80 → 복원 0.502 (오차 0.002)
- 한 칸 = 0.031이라 오차는 최대 0.016입니다. 쓸 만합니다.

**예시 2 (튀는 값이 섞인 텐서):** 대부분 −1 ~ +1인데, 한 칸이 가끔 600

- 범위를 −1 ~ 600으로 잡으면 scale = 601 / 255 = 2.357
- 0.5 → round(0.5 / 2.357) = 0 → zp와 같은 정수 → 복원 0.0 (**값이 사라짐**)
- −0.8, 0.3, 0.9 → 전부 0 또는 ±2.357 → **보통 값 전체가 뭉개집니다**
- 범위를 −1 ~ 1로 좁히면 보통 값은 살지만, 600은 1로 잘립니다(clip) → **중요한 신호가 사라집니다**
- 이것이 LLM을 8비트로 바꾸기 어려운 핵심 이유입니다. 넓게 잡아도 망하고 좁게 잡아도 망합니다.

<figure>
<svg role="img" aria-label="튀는 값이 있는 텐서를 uint8 256칸에 담을 때, 범위를 넓게 잡으면 보통 값이 한두 칸에 몰려 뭉개지고, 좁게 잡으면 튀는 값이 잘린다" viewBox="0 0 960 260" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<text x="20" y="26" fill="currentColor" stroke="none" font-size="14" font-weight="700">넓게: 범위 −1 ~ 600, 한 칸 2.36</text>
<line x1="20" y1="70" x2="900" y2="70"/>
<rect x="20" y="50" width="4" height="20" style="fill:#c62828;stroke:#c62828"/>
<text x="20" y="92" fill="currentColor" stroke="none" font-size="11">보통 값 99.9%가 이 한두 칸에 몰림 (0.3, 0.5, 0.9 → 모두 0)</text>
<rect x="892" y="50" width="8" height="20" style="fill:#00a862;stroke:#00a862"/>
<text x="900" y="92" text-anchor="end" fill="currentColor" stroke="none" font-size="11">600은 정확히 담김</text>
<text x="20" y="140" fill="currentColor" stroke="none" font-size="14" font-weight="700">좁게: 범위 −1 ~ 1, 한 칸 0.0078</text>
<line x1="20" y1="184" x2="900" y2="184"/>
<rect x="20" y="164" width="880" height="20" style="fill:#00a862;fill-opacity:.25;stroke:#00a862"/>
<text x="20" y="206" fill="currentColor" stroke="none" font-size="11">보통 값은 256칸에 고르게 퍼짐 (오차 0.004 이하)</text>
<text x="900" y="206" text-anchor="end" style="fill:#c62828" stroke="none" font-size="11">600 → 1로 잘림 (clip)</text>
<text x="20" y="246" fill="currentColor" stroke="none" font-size="12">해결책 후보: 칸을 더 촘촘하게(int16, 65,536칸) · 튀는 값이 지나가는 계산을 정수 밖(CPU fp32)으로 빼기 → 우리는 둘 다 썼다</text>
</svg>
<figcaption>그림 1-3. 같은 256칸에 무엇을 담을지의 문제. 튀는 값 하나 때문에 나머지 전부가 희생되거나, 튀는 값이 잘린다.</figcaption>
</figure>

#### int16 dynamic fixed point (MLP NB에 쓴 방식)

16비트 정수(−32768 ~ 32767)에 **소수점 위치 fl(fractional length)** 하나만 정합니다. zero point가 없고, 0을 중심으로 대칭입니다.

```
양자화:   q = clamp( round(x × 2^fl), −32768, 32767 )
복원:     x ≈ q / 2^fl
한 칸 = 1 / 2^fl
```

- 최댓값 600을 담아야 하면: 600 × 2^fl ≤ 32767 → fl = 5 (600 × 32 = 19,200) → 한 칸 = 1/32 = 0.031
  - 0.5 → 16 → 복원 0.5 (정확), 0.3 → round(9.6) = 10 → 0.3125 (오차 0.0125)
  - **uint8로 넓게 잡았을 때 한 칸 2.36과 비교하면 75배 촘촘합니다.** 600도 담고 보통 값도 삽니다.
- 최댓값이 10이면 fl = 11 → 한 칸 0.00049
- "dynamic"은 텐서마다 fl을 따로 정한다는 뜻입니다.
- 대가: NPU에서 느립니다. HCX 한 층 실측(4토큰 NB): 어텐션 uint8 3.50ms, 어텐션 int16 15.9ms(4.5배), MLP uint8 2.92ms, MLP int16 11.06ms(3.8배). 메모리도 2배입니다.
- **Acuity에서 int16은 dynamic_fixed_point로만 됩니다.** asymmetric_affine int16, symmetric_affine int16, perchannel int16은 지원하지 않습니다(PROGRESS.md 기록).

#### NPU 안에서 정수 행렬 곱은 어떻게 계산되나

양자화는 "입력"만 정수로 바꾸는 것이 아닙니다. **가중치도 정수로 바뀌고, 곱셈과 덧셈도 정수로 합니다.** Acuity는 ONNX의 `MatMul(입력, 가중치 상수)`를 `fullconnect`라는 연산으로 바꾸고, 가중치 행렬 전체에 scale·zero point 하나씩을 정합니다(텐서당 하나, per-tensor).

실수 행렬 곱 `y = Σ_k x_k × w_k` 를 정수로 하면:

```
x_k ≈ (qx_k − zx) × sx          (입력: uint8)
w_k ≈ (qw_k − zw) × sw          (가중치: uint8)
y   ≈ sx × sw × Σ_k (qx_k − zx)(qw_k − zw)      ← Σ 부분은 정수 곱셈·덧셈만 (int32 누적기)
qy  = round( y / sy ) + zy      ← 출력 scale로 다시 uint8
    = round( (sx × sw / sy) × 정수합 ) + zy
```

- NPU가 실제로 하는 일은 **8비트 × 8비트 곱을 int32에 계속 더하고**, 마지막에 배율 `sx × sw / sy` 한 번 곱해 다시 8비트로 줄이는 것입니다. 이것이 8비트가 빠른 이유입니다.
- **bias(더하는 상수)는 int32**이고, scale이 `sx × sw`로 정해집니다. 누적기에 그대로 더하기 위해서입니다.
- int16(dynamic fixed point)도 같은 원리입니다. 16비트 × 16비트를 더 넓은 누적기에 더하고, 소수점 위치(fl)만 맞춰 줍니다.

**실제 파일로 확인 (HCX v6b 12층 어텐션 NB의 `blk_uint8.quantize`):**

| 텐서 | 정밀도 | 범위 | scale | zero point |
|---|---|---|---|---|
| o 행렬 곱의 입력 (어텐션 가중합 결과) | u8 | −1.36 ~ 1.36 | 0.01066 | 128 |
| o 행렬 곱의 **가중치** Wo (2048 × 1024) | u8 | −0.387 ~ 0.391 | 0.003049 | 127 |
| o 행렬 곱의 bias | **i32** | — | 3.2499 × 10⁻⁵ | 0 |
| o 행렬 곱의 출력 | u8 | −0.56 ~ 1.00 | 0.00613 | 92 |

- bias scale 3.2499 × 10⁻⁵ = 입력 scale 0.01066 × 가중치 scale 0.003049 입니다. 위 공식 그대로입니다.
- 가중치 2백만 개(2048 × 1024)가 **scale 하나**를 같이 씁니다. 가중치 범위가 ±0.39라서 한 칸 0.003입니다. 우리 결과(TF 99.3%)를 보면 가중치 쪽 손실은 크지 않았습니다. 문제는 늘 activation(중간값) 쪽이었습니다.

**같은 NB 안의 다른 중간값들 (어디가 넓고 어디가 좁은지):**

| 중간값 | 범위 | uint8 한 칸 |
|---|---|---|
| 어텐션 점수 q·kᵀ (√d로 나누기 전) | −87.1 ~ 72.7 | 0.627 |
| 어텐션 점수 q·kᵀ/√d | −7.70 ~ 6.43 | 0.0554 |
| 점수 + 마스크 (softmax 입력) | −37.4 ~ 6.43 | 0.172 |
| softmax 출력 | 0 ~ 0.994 | 0.0039 |
| 어텐션 가중합 (o 곱 입력) | −1.36 ~ 1.36 | 0.0107 |
| 입력 h (RMSNorm 후) | −16.9 ~ 12.0 | 0.113 |

√d로 나누기 전 점수는 범위가 넓어 한 칸이 0.63이나 됩니다. 나눈 뒤에도 한 칸 0.055입니다. 하지만 softmax는 큰 점수 몇 개가 결과를 거의 정하기 때문에, 작은 점수 차이가 뭉개져도 결과(softmax 출력)는 크게 바뀌지 않습니다. 그래서 어텐션 NB는 uint8로도 블록 cos 0.9999 이상이 나옵니다.

#### 그 밖의 방식 (우리가 시도했거나 검토한 것)

| 방식 | 뜻 | 우리 결과 |
|---|---|---|
| perchannel symmetric int8 (pcq) | 출력 채널마다 scale을 따로 | Kanana L03 Δcos 0.9425 (uint8 0.940과 거의 같음, E10) |
| int4 / uint4 | 4비트 | Acuity quantize 단계 버그로 실패 (E10) |
| qbf16 / bf16 | 16비트 실수 | PC 시뮬레이션은 가장 좋았지만(30/32) NB export에서 `Fatal 64768`로 실패 (E4) |
| fp32 NB | 양자화 안 함 | 토큰당 7.28초. NPU가 소프트웨어로 흉내 냄 (E4) |
| hybrid (`--hybrid`) | 한 NB 안에서 층마다 다른 정밀도 | Acuity 내부 TypeError로 실패 (E8) |

### 1.6 calib(보정 데이터)과 KL divergence: scale을 어떻게 정하나

scale을 정하려면 "이 텐서에 실제로 어떤 값이 들어오는지"를 알아야 합니다. 그래서 **대표 입력을 모델에 여러 번 넣어 보고 텐서마다 값의 분포(히스토그램)를 모읍니다.** 이 대표 입력이 **calib(calibration data, 보정 데이터)** 입니다.

모인 분포에서 범위를 정하는 방법(`--algorithm`)은 여러 가지입니다.

| 방법 | 범위 = | 특징 |
|---|---|---|
| normal (min-max) | 본 값 중 최솟값 ~ 최댓값 | 튀는 값 하나에 범위가 끌려감 |
| moving_average | 배치마다 min/max의 이동 평균 | 튀는 값 영향을 덜 받음 |
| **kl_divergence (우리가 씀)** | 원래 분포와 양자화한 분포의 차이(KL)가 가장 작은 잘림 지점 | 드문 튀는 값은 자르고, 자주 나오는 값을 촘촘하게 담음 |

**KL divergence(쿨백-라이블러 발산):** 두 분포가 얼마나 다른지 재는 수입니다. `KL(P‖Q) = Σ P(i) × log(P(i) / Q(i))`. P는 원래 값의 히스토그램, Q는 어떤 잘림 지점으로 양자화했을 때의 히스토그램입니다. 잘림 지점을 바꿔 가며 KL이 가장 작은 것을 고릅니다.

**calib에서 우리가 배운 것 (전부 실측):**

1. **개수가 적으면 범위를 잘못 잡습니다.** Acuity 기본값은 20개입니다. Kanana에서 20개로는 MLP 범위가 ±10으로 잡혔는데, 실제로는 ±600까지 튀었습니다(E13). 20개 안에 튀는 토큰이 거의 없었기 때문입니다.
2. **다양해야 합니다.** SmolLM2에서 calib 1개 → 다양한 프롬프트 10개로 바꾸자 cos 0.11 → 0.93 (E3).
3. **모든 위치를 덮어야 합니다.** 4토큰 NB는 "4칸 중 몇 번째 칸인지"와 "문장의 몇 번째 위치인지"에 따라 값이 다릅니다. Kanana 4토큰 calib은 문장당 창 2개(입력 직후, 답 끝)만 썼더니 범위가 좁았습니다(E16). HCX에서는 6토큰 간격으로 모든 위치에 창을 깔았습니다(183창, E19).
4. **평가 문장(르엘 220)은 절대 넣지 않습니다.** 넣으면 평가 점수가 부풀려집니다(시험 문제로 공부한 셈). 파인튜닝 학습 발화(르엘과 비슷한 문장은 미리 제거한 것)에서 뽑았습니다.
5. **실제로 들어올 입력과 같은 모양이어야 합니다.** 그래서 calib 입력에 모델 자신의 답(greedy 생성)까지 붙여, 답을 만드는 동안의 값 분포도 포함했습니다.

### 1.7 LLM이 특히 양자화하기 어려운 이유 네 가지

| 현상 | 뜻 | 우리가 본 숫자 | 대응 |
|---|---|---|---|
| **outlier (튀는 값)** | 일부 채널이 다른 채널보다 수십~수백 배 큼 | Kanana residual ±47 vs 중앙값 0.5 (E10) | 덧셈·정규화를 CPU fp32로 (4장) |
| **massive activation** | 특정 토큰(공백, 마침표, 숫자, `<|im_start|>`)에서 MLP 출력이 폭발 | Kanana MLP ±600, calib 범위 ±10 (E13) | MLP int16 + calib 확대 (5장) |
| **attention sink** | 문장 맨 앞 토큰에 어텐션이 몰리고 그 값이 유난히 큼 | Qwen3.5 위치 0 activation 4.2 vs calib 범위 ±0.9 (E9) | 앞부분 토큰의 K/V를 PC에서 fp32로 미리 계산 (5.4) |
| **오차 누적** | 층마다 작은 오차가 다음 층 입력에 섞여 계속 커지고, 한 토큰이 틀리면 뒤 문장 전체가 바뀜 | 통짜 NB 첫 토큰은 회복해도 여러 토큰 생성 시 문맥 상실 (E7) | 층마다 fp32로 끊기 (4장), 자유 생성 일치로 검증 (8장) |

참고로 SmoothQuant(Xiao et al. 2023)는 튀는 값을 가중치 쪽으로 옮겨 activation 범위를 줄이는 기법입니다. 우리도 7월에 해 봤지만 uint8에서는 효과가 없었습니다(0/32, E4). 범위를 옮겨도 8비트 256칸이라는 한계는 그대로이기 때문입니다.

### 1.8 NPU, NB, Acuity, VIPLite: 도구와 용어

| 용어 | 뜻 |
|---|---|
| **T527** | Allwinner의 칩(SoC). CPU Cortex-A55 (우리 기록에는 4코어로 적혀 있음) + NPU. 월패드에 들어감 |
| **NPU** | 신경망 전용 계산기. T527은 VeriSilicon VIP9000NANOSI_PLUS, 약 2 TOPS(초당 2조 번 정수 연산) |
| **ONNX** | 신경망 계산 그래프를 저장하는 표준 파일 형식. "어떤 연산을 어떤 순서로" + 가중치 |
| **Acuity Toolkit (pegasus)** | VeriSilicon이 주는 변환 도구. ONNX를 읽어(import) 양자화하고(quantize) NB로 만듦(export). 우리는 6.12 버전, Docker `t527-npu:v1.2` 안에서 실행 |
| **NB (network binary)** | NPU가 바로 실행할 수 있게 컴파일된 파일. 가중치(양자화된)와 계산 명령이 들어 있음. 입력 모양이 고정(static shape)이라 길이가 바뀌는 입력을 못 받음 |
| **VivanteIDE** | NB를 만들 때 필요한 컴파일러·시뮬레이터 라이브러리(5.7.2). export 단계에서만 씀 |
| **VIPLite** | 보드에서 NB를 메모리에 올리고 실행하는 런타임 라이브러리(`libVIPlite.so`). `vip_create_network`, `vip_run_network` 같은 C 함수 |
| **awnn** | Allwinner가 VIPLite를 감싼 더 쉬운 C 래퍼. 우리 실행기는 awnn 대신 VIPLite를 직접 부름 |
| **vpm_run** | NB 하나를 입력 파일로 한 번 돌려 보는 명령줄 도구 |
| **host** | NPU가 아닌 CPU 쪽. "host fp32" = CPU에서 32비트 실수로 계산 |
| **calib** | 양자화 범위를 정하려고 넣어 보는 대표 입력 (1.6) |
| **inputmeta.yml** | Acuity에 "입력이 몇 개고 calib 파일이 어디 있는지" 알려 주는 설정 파일 |
| **.quantize 파일** | 텐서마다 정해진 scale·zero point·fl이 적힌 결과 파일 |
| **cos (코사인 유사도)** | 두 벡터 방향이 얼마나 같은지. 1.0이면 같음. `cos = a·b / (|a||b|)`. 양자화 전후 hidden을 비교할 때 씀. 0.99와 0.999는 큰 차이 |
| **Δcos** | 블록 하나를 지난 뒤의 cos. 블록 단위 품질 |
| **TF (teacher forcing)** | 정답(PC FP32 답)을 한 토큰씩 넣어 주면서 보드의 다음 토큰이 PC와 같은 비율 (8장) |
| **르엘 220** | 서버팀에서 받은 실제 월패드 발화 220개. 평가 전용, 학습·calib에 절대 안 넣음 |
| **파인튜닝** | 이미 학습된 모델을 우리 데이터(월패드 응답)로 추가 학습한 것. 양자화와는 별개 단계 |

**T527 NPU의 제약 (전부 실험으로 확인):**

1. 빠른 길은 **8비트 정수**뿐입니다. int16은 3~5배 느리고, 실수(fp32)는 소프트웨어 흉내라 토큰당 7초입니다.
2. NB 입력 모양이 **고정**입니다. 문장 길이가 바뀌어도 같은 모양으로 넣어야 해서, 빈 칸은 0으로 채우고 마스크로 가립니다.
3. 한 프로세스가 올릴 수 있는 **NB 총량은 약 1.8GB 미만**입니다. Kanana 어텐션·MLP 전부 int16(1.82GB)은 로드 중 멈췄습니다(E13).
4. NB 호출 한 번마다 **고정 비용**이 있습니다. 16토큰 NB 한 번이 1토큰 NB 16번보다 4.9~6.4배 빨랐습니다(E15).
5. CPU와 NPU는 **같은 DRAM을 같이 씁니다.** 데이터를 "보내는" 복사는 없고, CPU가 쓴 메모리를 NPU가 읽도록 캐시를 비우는(flush) 정도입니다.

---

## 2. 통짜 NB는 왜 안 됐나 (7월 15일 ~ 8월 11일)

"통짜"는 HuggingFace 모델 파일 전체(임베딩 + 모든 층 + lm_head)를 **ONNX 파일 하나**로 내보내고, 그것을 Acuity로 **NB 하나**로 바꾸는 방식입니다. CNN(이미지 분류, 음성 인식)은 원래 이렇게 하고, 우리 STT(KoCitrinet, Conformer)도 이렇게 해서 성공했습니다. 그래서 LLM도 처음엔 이렇게 했습니다.

### 2.1 출발점: 같은 계열 NPU에서 이미 한 사례를 따라 함

- 참고한 것: GitHub `petayyyy/a733_npu_driver`. Allwinner A733 칩(같은 VeriSilicon VIP 계열 NPU)에 SmolLM2(135M·360M)를 통짜 NB로 올린 공개 프로젝트입니다(135M 21 TPS 보고). 공개된 것 중 우리 칩과 가장 가까운 사례였습니다(`research_allwinner.md`).
- 그 프로젝트의 `make_real_llm_onnx.py`로 ONNX를 만들었습니다. 특징:
  - **입력 길이 32로 고정** (`token_ids [1, 32]`). NB는 입력 모양이 고정이라서입니다.
  - **KV 캐시 없음.** 토큰 하나를 만들 때마다 32칸 창 전체를 처음부터 다시 계산합니다.
  - RoPE의 cos·sin을 상수 표로 미리 넣음 (Acuity에 Cos 연산이 없어서)
  - RMSNorm을 Mul(x·x) → ReduceMean → Add ε → Sqrt → Reciprocal → Mul 기본 연산으로 풀어 씀
- 그 전에 **연산 지원부터 확인**했습니다(E1, 7/15). Transformer에 필요한 연산 33개를 하나씩 담은 작은 ONNX를 각각 Acuity에 넣어 봤습니다. 30개는 그대로 됐고, Cos·LayerNorm(opset17)·Gelu(opset20)는 안 돼서 다른 연산 조합으로 바꿨습니다(Cos(x) = Sin(π/2 − x) 등).

<figure>
<svg role="img" aria-label="통짜 방식은 토큰 32개 창을 넣어 NB 하나가 임베딩부터 lm_head까지 전부 계산하고, 어휘 전체 점수 32줄을 내보낸다. 토큰 하나를 만들 때마다 창 전체를 다시 계산한다" viewBox="0 0 960 200" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="20" y="60" width="140" height="60" rx="6"/><text x="90" y="86" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">token_ids</text><text x="90" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">[1, 32] 고정</text>
<line x1="160" y1="90" x2="200" y2="90" marker-end="url(#a3)"/>
<rect x="200" y="40" width="520" height="100" rx="8" style="stroke:#c62828;stroke-width:2"/>
<text x="460" y="64" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">NB 하나 (SmolLM2 124MB / Qwen2.5 393MB, uint8)</text>
<rect x="215" y="76" width="80" height="44" rx="4"/><text x="255" y="103" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">임베딩</text>
<rect x="305" y="76" width="200" height="44" rx="4"/><text x="405" y="96" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">층 × 24~30</text><text x="405" y="112" text-anchor="middle" fill="currentColor" stroke="none" font-size="10">Norm·덧셈까지 전부 정수</text>
<rect x="515" y="76" width="90" height="44" rx="4"/><text x="560" y="103" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">최종 Norm</text>
<rect x="615" y="76" width="90" height="44" rx="4" style="stroke:#c62828"/><text x="660" y="103" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">lm_head</text>
<line x1="720" y1="90" x2="760" y2="90" marker-end="url(#a3)"/>
<rect x="760" y="60" width="180" height="60" rx="6"/><text x="850" y="86" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">logits</text><text x="850" y="104" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">[1, 32, 어휘] uint8</text>
<text x="460" y="176" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">다음 토큰을 만들 때마다 창을 한 칸 밀고 NB 전체를 다시 실행 (KV 캐시 없음)</text>
</svg>
<figcaption>그림 2-1. 7월에 시도한 통짜 NB. 정규화, 덧셈, 어휘 점수까지 모두 NPU 안에서 정수로 계산했다.</figcaption>
</figure>

### 2.2 시간순으로 무엇이 일어났나

**① SmolLM2-135M, uint8 (E2, 7/16): 돌아는 가는데 답이 0/32**

- NB 124MB, 토큰당 93ms로 **컴파일과 실행은 됐습니다.**
- 그런데 PC(ONNX Runtime fp32)와 다음 토큰 비교 결과 **32칸 중 0칸 일치**. 'Rothschild', 'avorable' 같은 엉뚱한 희귀 단어가 나왔습니다.
- 여기서 "양자화 때문이구나" 하고 넘어가지 않고, **양자화를 끈 Acuity fp32 계산**을 PC 원본과 층별로 비교했습니다. 양자화 전에 이미 틀렸다면 양자화 탓이 아니기 때문입니다.

| 위치 | Acuity fp32 vs PC 원본 cos |
|---|---|
| 임베딩 출력 | 1.0000 |
| 0층 RMSNorm 출력 | **0.8750** ← 처음 갈라짐 |
| 0층 q 곱 | 0.9726 |
| 마지막 logits | **−0.3818** |

- **원인: Acuity 도구 버그.** Acuity는 3차원 텐서 `[1, 32, 576]`를 내부에서 4차원 `[1, 1, 32, 576]`으로 늘리는데, ReduceMean의 `axes=[2]`(hidden 축 평균)는 그대로 둡니다. 그러면 4차원에서 2번 축은 **시퀀스 축**이 되어, RMSNorm이 "숫자 576개의 평균"이 아니라 "토큰 32개의 평균"을 냅니다. 모든 층의 정규화가 틀리는 셈입니다.
- 증명: Acuity 출력과 `sq.mean(axis=1)`(시퀀스 축 평균)의 차이가 정확히 0이었습니다.
- **해결:** ONNX의 ReduceMean 61개를 `axes=[-1]`(항상 마지막 축)로 고침 → Acuity fp32가 **32/32 일치, cos 1.0000** (`M1_smollm2/patch_reducemean_axes.py`).
- **교훈 (이후 모든 작업의 원칙):** 양자화 결과가 나쁘면 **먼저 양자화를 끈 fp32 경로가 맞는지** 확인한다. 이 버그를 못 찾았으면 몇 주를 양자화 탓하며 보냈을 것입니다.
- 함께 고친 또 하나의 도구 버그: 마지막 토큰만 잘라내는 Slice 노드에서 Acuity가 크기를 −30으로 잘못 계산해 quantize가 죽었습니다. Slice를 빼고 32칸 전부의 logits를 내게 바꿨습니다(`patch_onnx_last_slice.py`).

**② 축을 고친 뒤에도 uint8은 0/32 (E2, E3)**

- 축을 고치고 fp32 NB(양자화 안 함)를 보드에서 돌리면 **말이 되는 토큰**이 나왔습니다. 그래프 자체는 맞다는 뜻입니다. 하지만 토큰당 **7.28초**였습니다. NPU가 실수 계산을 소프트웨어로 흉내 내기 때문입니다. 못 씁니다.
- uint8 NB는 여전히 0/32였습니다. calib을 1개에서 다양한 프롬프트 10개로 늘리자 PC 시뮬레이션 cos가 0.11 → 0.93으로 올랐지만, **보드에서는 다음 토큰 후보 5개가 모두 같은 값(+15.36)으로 묶였습니다.**
  - 이유: 출력 logits가 uint8이라 256칸뿐입니다. scale 0.12, zero point 128이면 최댓값은 (255 − 128) × 0.12 = 15.24 근처입니다. 점수가 높은 후보들이 **모두 최댓값 칸에 잘려 동점**이 되고, argmax는 그중 아무거나 고릅니다.

**③ Qwen2.5-0.5B로 옮겨 정밀도를 바꿔 봄 (E4, 7/20)**

한국어를 아는 모델(Qwen2.5-0.5B, 24층)로 바꾸고, 튀는 값을 줄이는 SmoothQuant와 정밀도를 조합했습니다. 아래는 PC 시뮬레이션(`pegasus inference --device CPU`) 결과입니다.

| 조합 | NB 크기 | 보드 토큰당 | 다음 토큰 일치 (32칸) | 상위 5개 겹침 |
|---|---|---|---|---|
| uint8 | 393MB | 198ms | 0/32 | 0.12 / 5 |
| SmoothQuant α0.5 + uint8 | 389MB | 191ms | 0/32 | 0.12 / 5 |
| SmoothQuant + int16 | 887MB | 약 300ms | **25/32** | 3.53 / 5 |
| SmoothQuant + qbf16 | — | — | **30/32** (cos 0.9965) | 4 / 5 |

- qbf16(16비트 실수)이 제일 좋았지만 NB를 만드는 export 단계에서 `Fatal 64768` 오류로 실패했습니다. fp32 NB도 모델이 커서 export가 안 됐습니다.
- **여기서 확정된 제약:** NPU에서 쓸 수 있는 것은 uint8과 int16뿐입니다.

**④ int16은 PC에선 25/32인데 보드에선 0/32 (E5)**

- 같은 NB를 보드에서 돌리자 출력의 **18~19%가 int16 최댓값(32767)에 붙어 버렸습니다**(포화, saturation).
- 창 길이를 32 → 16으로 줄이면 11%, 소수점 위치(fl)를 손으로 조정하면 4.7%, Acuity 6.21로 바꿔도 6.12와 같았습니다. 포화를 줄여도 상위 5개가 여전히 최댓값 동점이었습니다.
- **PC 시뮬레이션과 실제 보드가 다르게 계산합니다.** 보드 NPU의 누적기(accumulator) 폭이나 반올림 방식이 PC 흉내와 다른 것으로 추정합니다(확인 못 함). 이후 "PC 시뮬레이션 숫자를 믿지 말고 보드에서 직접 잰다"가 원칙이 되었습니다.

**⑤ lm_head를 CPU로 빼자 처음으로 말이 되는 토큰 (E6, 7/20) ← 분할의 씨앗**

- 생각: 어휘 점수(logits)는 ±60까지 넓게 퍼지는데, 그 직전 hidden은 ±3~30으로 좁습니다. **범위가 넓은 마지막 곱셈만 NPU 밖으로 빼면** 정수로 바꿀 값의 범위가 줄어듭니다.
- 방법: NB는 마지막 RMSNorm 출력(hidden)까지만 계산하고, `hidden × 임베딩표ᵀ`는 CPU에서 fp32로 계산합니다(SmolLM2 기준 576 × 49,152 곱, 약 1ms).
- 결과 (SmolLM2): 포화 0.05%, hidden cos 0.45, 그리고 **처음으로 실제 영어 토큰들**(' and', ',', '.', ' spot')이 프롬프트마다 다르게 나왔습니다. 직전까지는 'Rothschild' 같은 희귀어였습니다.
- 의외의 발견: 같은 실험에서 int16 hidden은 cos −0.17로 오히려 나빴습니다. uint8은 zero point가 보드 누적기의 치우침(bias)을 흡수하지만, int16 dfp는 zero point가 없어서 치우침이 그대로 남습니다.
- **원칙으로 채택: "범위가 넓거나 민감한 계산은 NPU에서 빼서 CPU fp32로 한다."** 이것이 12월 층 단위 분할의 출발점입니다.

**⑥ 남은 오차를 보정하려고 7가지를 시도했지만 실패 (E7, 7/20 ~ 8/11)**

| 시도 | 결과 |
|---|---|
| hidden을 [−50, 50]으로 자름 | cos 0.31 → 0.16 (튀는 값 자체가 정보라서 자르면 더 나빠짐) |
| 마지막 RMSNorm 배율 ÷ 8 (범위 축소 후 CPU에서 × 8) | cos 변화 없음 |
| 채널별 치우침 보정 (보드 − PC 차이 평균을 빼기) | 한국어 "한국의 수도는" cos 0.06 → **0.88** |
| 채널별 affine 보정 (배율 + 치우침) | 영어 코드 cos 0.33 → 0.92, 첫 토큰 상위 1개 2/6 |
| 더 큰 모델 SmolLM2-360M | cos 0.05~0.38 (135M보다 나쁨) |
| 창 64 | cos 0.7~0.8, 하지만 모든 프롬프트에 the/and/to만 반복 |
| Acuity `--MLE` (층별 오차 최소화) | Acuity 내부 오류로 중단 |

- **첫 토큰은 보정으로 꽤 살아났지만, 여러 토큰을 생성하면 오차가 쌓여 문맥을 잃었습니다.** 층이 깊을수록 나빠졌습니다.
- 7/20 v0.11에 대안 방향 네 가지를 적어 두었고, 위 표의 보정 실험(7/22~8/11)까지 해 본 뒤 통짜 방식을 멈췄습니다.
  1. **층별 NB + 층 사이 host fp32** ← 12월에 이것을 택함
  2. QAT (학습 중 양자화 흉내, 인프라 투자 큼)
  3. 새 Acuity 버전
  4. 다른 NPU

### 2.3 정리: 통짜가 안 된 이유 네 가지

<figure>
<svg role="img" aria-label="통짜 NB가 실패한 네 가지 원인: 도구 버그, 정수 전용 NPU, 오차 누적, 넓은 범위 값. 각각 우리가 찾은 해결책으로 이어진다" viewBox="0 0 960 290" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<text x="20" y="24" fill="currentColor" stroke="none" font-size="13" font-weight="700">원인</text><text x="560" y="24" fill="currentColor" stroke="none" font-size="13" font-weight="700">12월 해결책</text>
<rect x="20" y="36" width="440" height="50" rx="6" style="stroke:#c62828"/><text x="34" y="58" fill="currentColor" stroke="none" font-size="13">① 도구 버그: ReduceMean 축, Slice 크기</text><text x="34" y="76" fill="currentColor" stroke="none" font-size="11">fp32부터 틀림 → 층별로 PC와 비교해 찾음</text>
<line x1="460" y1="61" x2="555" y2="61" marker-end="url(#a4)"/>
<rect x="560" y="36" width="380" height="50" rx="6" style="stroke:#00a862"/><text x="574" y="58" fill="currentColor" stroke="none" font-size="12">axes=[-1] 패치 · 그래프를 직접 짜서 문제 연산 안 씀</text><text x="574" y="76" fill="currentColor" stroke="none" font-size="11">RMSNorm은 아예 CPU로 (4장)</text>
<rect x="20" y="100" width="440" height="50" rx="6" style="stroke:#c62828"/><text x="34" y="122" fill="currentColor" stroke="none" font-size="13">② NPU는 정수만 빠름: fp32 7.28초, qbf16 export 실패</text><text x="34" y="140" fill="currentColor" stroke="none" font-size="11">선택지 = uint8 / int16 뿐</text>
<line x1="460" y1="125" x2="555" y2="125" marker-end="url(#a4)"/>
<rect x="560" y="100" width="380" height="50" rx="6" style="stroke:#00a862"/><text x="574" y="122" fill="currentColor" stroke="none" font-size="12">정수로 할 부분만 NPU, 나머지는 CPU fp32</text><text x="574" y="140" fill="currentColor" stroke="none" font-size="11">어텐션 uint8 · MLP int16 (5장)</text>
<rect x="20" y="164" width="440" height="50" rx="6" style="stroke:#c62828"/><text x="34" y="186" fill="currentColor" stroke="none" font-size="13">③ 오차 누적: 24~30층 연속 정수 계산</text><text x="34" y="204" fill="currentColor" stroke="none" font-size="11">첫 토큰은 보정돼도 여러 토큰이면 문맥 상실</text>
<line x1="460" y1="189" x2="555" y2="189" marker-end="url(#a4)"/>
<rect x="560" y="164" width="380" height="50" rx="6" style="stroke:#00a862"/><text x="574" y="186" fill="currentColor" stroke="none" font-size="12">층마다 fp32로 끊기 (residual은 정수로 안 바꿈)</text><text x="574" y="204" fill="currentColor" stroke="none" font-size="11">블록마다 PC와 cos 측정 가능 (4장)</text>
<rect x="20" y="228" width="440" height="50" rx="6" style="stroke:#c62828"/><text x="34" y="250" fill="currentColor" stroke="none" font-size="13">④ 넓은 범위 값: logits ±60, residual ±47, MLP ±600</text><text x="34" y="268" fill="currentColor" stroke="none" font-size="11">256칸에 담으면 동점·뭉개짐</text>
<line x1="460" y1="253" x2="555" y2="253" marker-end="url(#a4)"/>
<rect x="560" y="228" width="380" height="50" rx="6" style="stroke:#00a862"/><text x="574" y="250" fill="currentColor" stroke="none" font-size="12">lm_head CPU · MLP int16 · calib 확대</text><text x="574" y="268" fill="currentColor" stroke="none" font-size="11">KV 캐시 + 고정 앞부분 fp32 (5장)</text>
</svg>
<figcaption>그림 2-2. 통짜 NB 실패 원인 네 가지와 12월에 각각을 해결한 방법.</figcaption>
</figure>

1. **도구(Acuity 6.12) 버그:** 큰 그래프를 import하면서 축이나 크기를 잘못 해석했습니다. 그래프가 클수록 이런 버그를 찾기 어렵습니다.
2. **NPU가 정수만 빠름:** 실수 NB는 7초/토큰이거나 export가 안 됩니다. 모든 계산을 uint8/int16으로 해야 했습니다.
3. **오차 누적:** 통짜 NB 안에서는 층 사이에 오차를 고칠 기회가 없습니다. 24층을 지나며 쌓인 오차가 그대로 나옵니다. 그리고 중간값을 꺼내 볼 수 없어서 **어느 층에서 망가졌는지도 모릅니다.**
4. **범위가 넓은 값이 많음:** 어휘 점수, residual stream, MLP 출력이 수십~수백까지 튑니다. 텐서 하나에 scale 하나인 방식(per-tensor)으로는 감당이 안 됩니다.

덧붙여 **KV 캐시가 없어서** 토큰마다 창 전체를 다시 계산해야 했고, 창(32)을 넘는 긴 답은 만들 수 없었습니다. 월패드 답(15~60토큰)과 질문을 합치면 32를 넘습니다.

---

## 3. 나누는 아이디어는 어디서 왔나

> **핵심: 블록으로 나누는 방식은 VeriSilicon(T527 NPU 설계사)의 GitHub 저장소 `VeriSilicon/acuity-models`에 있는 `qwen2.5_7b_decode.json`을 보고 가져왔습니다.**
> - **이 파일을 보기 전 (7월~8월): 모델 전체를 통짜 NB 하나로 만들었습니다.** 두 달 가까이 보정을 붙여 봤지만 생성이 살아나지 않았습니다(2장).
> - **이 파일을 본 뒤 (12/11): 디코더 블록마다 NB를 하나씩 만들고 KV 캐시는 밖에서 넣는 방식으로 바꿨고, 처음으로 제대로 동작했습니다.**

<figure>
<svg role="img" aria-label="VeriSilicon qwen2.5_7b_decode.json을 보기 전에는 통짜 NB 하나로 실패했고, 본 뒤에는 블록마다 NB를 만들어 성공했다" viewBox="0 0 960 200" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="vs" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="20" y="30" width="270" height="140" rx="8" style="stroke:#c62828;stroke-width:2"/>
<text x="155" y="56" text-anchor="middle" fill="currentColor" stroke="none" font-size="14" font-weight="700">보기 전 (7~8월)</text>
<rect x="60" y="72" width="190" height="50" rx="4" style="fill:#c62828;fill-opacity:.12"/>
<text x="155" y="102" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">모델 전체 = NB 1개</text>
<text x="155" y="150" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">생성 실패 (2장)</text>
<line x1="300" y1="100" x2="372" y2="100" marker-end="url(#vs)"/>
<rect x="380" y="40" width="200" height="120" rx="8" style="stroke:#1565c0;stroke-width:2"/>
<text x="480" y="66" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">12/11 오전</text>
<text x="480" y="92" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">VeriSilicon GitHub</text>
<text x="480" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">acuity-models</text>
<text x="480" y="128" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">qwen2.5_7b_decode.json</text>
<line x1="590" y1="100" x2="662" y2="100" marker-end="url(#vs)"/>
<rect x="670" y="30" width="270" height="140" rx="8" style="stroke:#00a862;stroke-width:2"/>
<text x="805" y="56" text-anchor="middle" fill="currentColor" stroke="none" font-size="14" font-weight="700">본 뒤 (12/11~)</text>
<rect x="690" y="72" width="70" height="50" rx="4" style="fill:#00a862;fill-opacity:.15"/><text x="725" y="102" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">블록 0</text>
<rect x="770" y="72" width="70" height="50" rx="4" style="fill:#00a862;fill-opacity:.15"/><text x="805" y="102" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">블록 1</text>
<text x="860" y="102" text-anchor="middle" fill="currentColor" stroke="none" font-size="13">…</text>
<rect x="880" y="72" width="50" height="50" rx="4" style="fill:#00a862;fill-opacity:.15"/><text x="905" y="102" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">N</text>
<text x="805" y="150" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">블록마다 NB, KV는 밖에서 → 동작</text>
</svg>
<figcaption>그림 3-0. 전환점은 VeriSilicon의 Qwen2.5 그래프 파일이었다.</figcaption>
</figure>

**순서대로:**

1. **7~8월, 통짜 NB:** 모델 전체를 ONNX 하나 → NB 하나로 만들었습니다. 2장의 실패가 전부 이 방식입니다.
2. **12/11 오전, VeriSilicon JSON 확인:** "VeriSilicon 모델 목록에 Qwen3.5가 올라왔는데 되나?"를 확인하다가 같은 저장소의 `qwen2.5_7b_decode.json`을 열었습니다. NPU 설계사가 **디코더 블록 하나를 NB 하나로 만들고, KV 캐시는 그래프 밖에서 입력으로 넣는다**는 것을 보고 이 구조를 그대로 가져왔습니다(아래 소절).
3. **12/11 같은 날, 블록 단위 변환:** Qwen3.5를 블록 단위로 바꿔 보드에서 층마다 정확도를 쟀습니다(E8).
4. **12/11 오후, 블록을 다시 어텐션과 MLP로:** Kanana에서 블록 하나를 통째로 NB로 만들었더니 깊은 층이 약했습니다. 가짜 양자화로 residual(±47)이 원인임을 찾아, 블록을 다시 어텐션 NB와 MLP NB로 쪼개고 그 사이의 덧셈과 RMSNorm을 CPU로 뺐습니다(E10). 이 부분은 VeriSilicon 파일에 없던 것으로, 우리가 덧붙인 것입니다.

**참고 (배경 지식):**
- 7월 조사(아래 3.1 표)에서 "큰 행렬 곱만 NPU, 민감한 계산은 CPU"라는 일반론(mllm-NPU 논문 등)은 읽었습니다.
- 7/20 기록에도 "층별 NB"가 남은 방향 후보 네 개 중 하나로 적혀 있습니다.
- 하지만 실제로 실행하지는 않았습니다. 이 칩에서 어떤 모양으로 나누면 되는지 구체적으로 보여 준 것은 VeriSilicon 파일이었습니다.
- acuity-models 저장소 자체는 7월 조사 목록에도 있었지만, 그때는 "prefill/decode 그래프가 있다" 정도만 적었고 블록 구조는 12/11에 파일을 열어 보고서야 확인했습니다.

### 3.1 외부 사례 (7/15 조사, `research_*.md`)

| 출처 | 무엇을 봤나 | 우리에게 준 것 |
|---|---|---|
| **mllm-NPU / llm.npu** (Xu et al., ASPLOS'25, arXiv:2407.05858) | 스마트폰 NPU에서 LLM을 돌린 연구. NPU는 고정 모양과 텐서당 scale 하나만 되므로, **큰 정수 행렬 곱만 NPU에 두고 정규화·softmax·튀는 채널(약 0.1%)은 CPU에서** 처리. 프롬프트를 고정 길이 조각으로 잘라 넣음 | "NPU = 행렬 곱 담당, CPU = 민감한 계산 담당"으로 나누는 구조, 고정 길이 조각 처리(우리 4토큰 NB) |
| **RK3588 + llama.cpp 실험** (clehaxze, 2023) | Rockchip NPU에서 **모든 층을 INT8로 돌리자 gibberish**(말이 안 되는 출력). 행렬 곱만 NPU로 보내는 부분 오프로드만 동작 | 통짜 INT8은 다른 칩에서도 실패한다는 증거 |
| **NXP i.MX 8M Plus `vsi_npu`** (같은 VeriSilicon Vivante NPU) | ONNX Runtime 실행 시 Mul, Div, Reshape, Cast 등 Transformer에 많은 연산이 CPU로 떨어짐. NXP는 결국 생성형 AI를 이 NPU가 아닌 다음 세대 칩으로 넘김 | 같은 계열 NPU는 Transformer 전체를 한 그래프로 못 돌린다는 신호, "처음부터 CPU/NPU 혼합으로 설계하라" |
| **VeriSilicon `acuity-models`** (`qwen2.5_7b_decode.json`, `llama2_7b_prefill.json`) | 칩 제조사가 LLM 그래프를 prefill용과 decode용으로 나눠서 공개함 (그래프 구조 JSON만, 가중치·실행 가능한 NB는 없음). 7월에는 목록만 봤고, 12/11에 파일을 열어 **블록 단위 구조**를 확인함(아래) | **블록 하나 = NB 하나, KV 캐시는 밖에서 입력**: 지금 구조의 직접적인 계기 |
| **Rockchip RKLLM** | 고정 크기 KV 버퍼를 로드할 때 한 번 잡고 재사용 | KV 캐시를 NB 입력 버퍼 안에 고정 크기로 둠(7장) |

#### 12/11에 열어 본 파일: VeriSilicon `acuity-models`의 Qwen2.5-7B 블록 그래프 (직접적인 계기)

**저장소:** https://github.com/VeriSilicon/acuity-models
- VeriSilicon(T527 NPU를 설계한 회사)이 Acuity로 변환한 모델 그래프를 모아 둔 공식 저장소입니다.
- 12/11 11:15(KST)에 로컬로 내려받았습니다. 위치는 `/home/nsbb/travail/claude/T527/acuity-models`이고, 당시 최신 커밋은 `344f942`(2026-09-10)입니다.

**계기:** "README의 LLM 목록에 Qwen3.5-0.8B가 올라왔는데 T527에서 되나?"를 확인하려고 내려받았습니다.
- Qwen3.5 항목은 README에 Hugging Face 링크만 있고 실제 파일은 없었습니다.
- 그래서 같은 저장소에 실제로 들어 있는 LLM 파일을 열어 봤습니다.

**열어 본 파일 2개:**

1. `models/qwen2.5_7b_decode/qwen2.5_7b_decode.json` (34,886바이트)
   - 그래프 이름(MetaData.Name)이 **`qwen_2.5_7b_block0_decode`**입니다. 모델 전체가 아니라 **디코더 블록 0번 하나**만 들어 있습니다.
   - 입력 5개:
     - `input_ids` `[1, 1, 3584]`: 이름은 input_ids지만 토큰 번호가 아니라 **블록에 들어오는 hidden 벡터**입니다(Qwen2.5-7B의 폭이 3584). 임베딩은 그래프 밖에서 합니다.
     - `attention_mask` `[1, 1, 1, 512]`: 문맥 512칸짜리 마스크
     - `Gather_1`, `Gather_2` `[1, 1, 1, 128]`: RoPE용 cos·sin. 그래프 밖에서 계산해 넣습니다.
     - **`past_key_values` `[1, 2, 1, 511, 4, 128]`: 지난 511토큰의 K·V 캐시를 입력으로 받습니다.** (2 = K와 V, 4 = KV 머리 수, 128 = 머리 차원)
   - 출력 2개:
     - `logits`: 이름과 달리 **블록 출력 hidden**입니다(마지막 연산이 residual 덧셈).
     - `presents`: 새 토큰의 K·V. 캐시에 붙이는 일은 그래프 밖에서 합니다.
   - 안에 든 연산(83개):
     - `rmsnormalize` 2개 (input_layernorm, post_attention_layernorm)
     - `fullconnect` 7개: q·k·v·o, gate·up·down. 출력 폭은 q 3584, k·v 512, o 3584, gate·up 18944, down 3584
     - RoPE(multiply·neg·concat), 어텐션 점수 `matmul`, `softmax` 1개, SwiGLU(`swish`)
     - residual `add` 2개
     - 즉 **어텐션 + MLP + residual이 한 그래프에 다 들어 있는 디코더 블록 한 층**입니다.
2. `models/qwen2.5_7b_prefill/qwen2.5_7b_prefill.json` (32,054바이트)
   - 이름 **`qwen_2.5_7b_block0_prefill`**: 역시 블록 0번 하나입니다.
   - 입력이 `[256, 1, 3584]`(256토큰을 한 번에), 마스크 `[1, 1, 256, 256]`, cos·sin `[1, 256, 1, 128]`이고, past KV 입력은 없습니다. 입력 처리용 그래프입니다.

**여기서 가져온 것:**
- **모델 전체를 NB 하나로 만들지 않는다. 디코더 블록 하나 = NB 하나.** 층 수만큼 NB를 만들고, CPU 쪽 프로그램이 차례로 부릅니다.
- **KV 캐시는 NB 안에 저장하지 않고 입력(past)으로 넣고, 새 K·V는 출력으로 받는다.** 캐시 관리는 CPU가 합니다.
- **임베딩, RoPE cos·sin, 마스크는 그래프 밖에서 만들어 넣는다.**
- **입력 처리(prefill, 여러 토큰)와 생성(decode, 1토큰)은 그래프를 따로 만든다.** 우리는 나중에 4토큰 NB 하나로 둘을 합쳤습니다(7.3절).

**그대로 쓸 수 없던 것:**
- 이 JSON은 우리 Acuity 6.12에 없는 `rmsnormalize` 단일 연산을 씁니다. 더 새 버전 기준입니다. 그래서 RMSNorm은 기본 연산으로 풀어 쓰고, 축은 `[-1]`로 고정했습니다(2.2절 버그).
- 가중치(.data)와 NB는 없고 그래프 구조만 있습니다. 정확도·속도 결과도 없습니다.
- VeriSilicon 그래프는 블록 하나에 residual 덧셈과 RMSNorm까지 다 넣습니다. 우리는 이 구조로 Kanana를 만들었다가 깊은 층에서 residual(±47) 때문에 정확도가 떨어져서, **블록을 다시 어텐션 NB와 MLP NB로 쪼개고 residual·RMSNorm은 CPU로** 뺐습니다(E10). 이 부분이 VeriSilicon 구조와 우리 구조의 차이입니다.

**바로 이어진 일 (같은 날):**
- 11:30경 Qwen3.5 블록 변환 계획을 세웠습니다. 계획에는 "VeriSilicon은 블록 하나를 NB 하나로 + KV/state는 그래프 밖에서 입력으로 처리함"이라고 적었습니다.
- 그 계획대로 `M4_qwen35/scripts/make_qwen35_block_onnx.py`를 작성했습니다. 코드 주석: "state / KV live OUTSIDE the graph (inputs + outputs), VeriSilicon block-NB style".
- 오후에는 Kanana에 적용해 ATT/MLP 분할까지 갔습니다(`6d55e96`, 12/11 15:29).

### 3.2 우리 실험에서 이어진 흐름

<figure>
<svg role="img" aria-label="분할 아이디어가 발전한 순서: 7월 lm_head를 CPU로 분리, 7월 기록의 다음 방향 1번 층별 NB, 12월 Qwen3.5에서 블록 단위 NB와 DeltaNet 상태 분리, 12월 Kanana에서 층을 어텐션과 MLP로 다시 나누고 덧셈을 CPU로" viewBox="0 0 960 230" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="10" y="40" width="210" height="110" rx="8"/>
<text x="115" y="64" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">7/20 E6</text>
<text x="115" y="86" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">lm_head만 CPU fp32로</text>
<text x="115" y="106" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처음으로 말이 되는 토큰</text>
<text x="115" y="126" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">"민감한 건 host fp32로"</text>
<line x1="220" y1="95" x2="250" y2="95" marker-end="url(#a5)"/>
<rect x="250" y="40" width="210" height="110" rx="8"/>
<text x="355" y="64" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">7/20 v0.11 기록</text>
<text x="355" y="86" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">다음 방향 1번:</text>
<text x="355" y="106" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">"층별 NB, 사이는 host FP32"</text>
<text x="355" y="126" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(4개월 보류)</text>
<line x1="460" y1="95" x2="490" y2="95" marker-end="url(#a5)"/>
<rect x="490" y="40" width="210" height="110" rx="8"/>
<text x="595" y="64" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">12/11 E8 Qwen3.5</text>
<text x="595" y="86" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">층 하나 = NB 하나</text>
<text x="595" y="106" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">DeltaNet 상태는 CPU로</text>
<text x="595" y="126" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">Δcos 0.54 → 0.987</text>
<line x1="700" y1="95" x2="730" y2="95" marker-end="url(#a5)"/>
<rect x="730" y="40" width="220" height="110" rx="8" style="stroke:#00a862;stroke-width:2"/>
<text x="840" y="64" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">12/11 E10 Kanana</text>
<text x="840" y="86" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">층을 ATT·MLP로 또 나눔</text>
<text x="840" y="106" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">덧셈·Norm CPU fp32</text>
<text x="840" y="126" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">L03 Δcos 0.940 → 0.991</text>
<text x="480" y="190" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">매 단계 같은 질문: "어느 텐서가 정수에 안 담기나?" → 그 텐서가 지나가는 계산을 CPU로 뺀다</text>
<text x="480" y="212" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">찾는 방법은 매번 같다: 텐서 하나씩만 가짜 양자화(fake-quant)해 보고 cos가 떨어지는 곳을 찾음</text>
</svg>
<figcaption>그림 3-1. "CPU로 빼는 범위"가 lm_head 하나에서 층 사이 계산 전부로 넓어진 과정.</figcaption>
</figure>

**12/11 E8: Qwen3.5-0.8B에서 층 단위 NB를 처음 만듦**

- 7/20에 적어 둔 방향 1번("층별 NB")을, VeriSilicon JSON에서 확인한 블록 구조 그대로 실행했습니다. 층 하나를 NB 하나로 만들고, KV 캐시와 상태는 그래프 밖에서 넣고 빼며, 층마다 PC 원본과 비교했습니다.
- 이 모델은 24층 중 18층이 DeltaNet(선형 어텐션)이라는 특이한 구조라 "상태(state) S"라는 값을 층마다 들고 다닙니다.

| 블록 | 방식 | 보드 Δcos | NPU 시간 |
|---|---|---|---|
| 일반 어텐션 층 | NB 하나 uint8 | 0.971 / 0.991 | 3.5~3.9ms |
| DeltaNet 층 | NB 하나 uint8 | **0.54** | 6.2ms |
| DeltaNet 층 | NB 하나 int16 | 0.999 | 28.9ms |
| DeltaNet 층 | **행렬 곱은 NPU uint8, 상태 계산은 CPU fp32** | **0.987~0.988** | 3.8~4.0ms |

- **원인을 찾은 방법 = 가짜 양자화(fake quantization):** PC에서 fp32로 계산하면서, 텐서 **하나씩만** "uint8로 바꿨다가 되돌리기"를 해 봅니다. 결과가 크게 나빠지는 텐서가 범인입니다. 상태 S는 보통 값이 0.0009인데 범위가 ±4.5라서, uint8로 바꾸면 거의 0이 됐습니다(S 하나만 가짜 양자화해도 cos 0.73).
- Acuity의 `--hybrid`(일부 연산만 int16)는 내부 오류로 실패했습니다. 그래서 **그래프를 직접 잘라서** 문제 계산을 CPU로 뺐습니다.
- Qwen3.5 24층을 이어 붙여 보니 다음 토큰 일치 69~83%로 동작은 했지만, 원본 모델 자체의 한국어 지식이 약해서 모델을 Kanana로 바꿨습니다(E9).

**12/11 E10: Kanana-2-o-1.3B에서 층을 다시 어텐션과 MLP로 나눔 ← 지금 구조의 완성**

- 층 하나를 NB 하나(uint8)로 만들었더니 0층은 Δcos 0.9977로 좋았는데 **3층은 0.940**이었습니다.
- 가짜 양자화로 찾아보니 **어텐션 내부는 cos 0.9999 이상으로 멀쩡**했고, 문제는 **층 안의 residual stream**이었습니다. 중앙값은 0.5인데 특정 칸이 ±47까지 튀었습니다. NB 하나 안에 "x + 어텐션 출력"과 그 뒤 RMSNorm이 들어 있으면, 이 ±47짜리 x가 uint8로 바뀌어야 합니다.
- 그래서 **층을 두 NB로 나누고, 그 사이의 덧셈과 RMSNorm을 CPU fp32로** 뺐습니다. 3층 Δcos가 0.940 → **0.9908**, 0층 0.9977 → 0.9987이 됐습니다.
- perchannel int8(pcq)은 0.9425로 효과가 없었고, int16은 1.0이지만 층당 32ms로 느렸습니다.
- 이후 HCX, Qwen2.5도 같은 구조를 씁니다.

### 3.3 "범인 텐서"를 찾은 방법: 가짜 양자화 (fake quantization)

**아이디어:** 보드에서는 중간값을 꺼내 볼 수 없습니다. 그래서 PC에서 층 하나를 fp32로 계산하면서, **중간 텐서 하나만** "uint8로 바꿨다가 바로 실수로 되돌리는" 흉내를 냅니다. 그 텐서 하나 때문에 결과가 얼마나 망가지는지 보면, 정수로 바꾸면 안 되는 텐서가 어디인지 보입니다.

```python
# M5_kanana/scripts/diag_fakequant.py 핵심 (요약)
def fake_quant(v, lo, hi):              # lo, hi = calib에서 본 그 텐서의 최솟값, 최댓값
    sc = (hi - lo) / 255; zp = round(-lo / sc)
    return (clip(round(v / sc) + zp, 0, 255) - zp) * sc   # uint8로 갔다가 돌아온 값

for 텐서 in ["x", "h_in", "q", "k", "v", "scores", "probs", "attn_o", "o_proj", "x1", "h_post", "gu", "down", "y"]:
    y_fq = 층_계산(나머지는 fp32, 이 텐서만 fake_quant)
    Δcos = cos(y_fq − x, y_정답 − x)       # 층이 더한 "변화량"끼리 비교
```

- **Δcos를 쓰는 이유:** y와 x는 residual 덕분에 원래 비슷해서, `cos(y, y_정답)`은 층이 망가져도 0.99가 나옵니다. 층이 **더한 부분**(y − x)끼리 비교해야 차이가 보입니다.

**Kanana 3층 결과 (`M5_kanana/README.md` 3.2절):**

| 이 텐서 하나만 uint8로 | 범위 | 중앙값 크기 | Δcos |
|---|---|---|---|
| **x (층 입력 residual)** | −18.9 ~ **46.9** | 0.50 | **0.9888** |
| **x1 (어텐션 후 residual)** | −12.7 ~ 32.7 | 0.52 | **0.9946** |
| **y (층 출력 residual)** | −15.9 ~ 40.2 | 0.54 | **0.9915** |
| o_proj 출력 | −19.6 ~ 8.7 | 0.21 | 0.9979 |
| gate·up, down | — | — | 0.9986 |
| q, k, v, scores, probs, attn_o | — | — | 0.9999 이상 |

- residual 세 개(x, x1, y)만 눈에 띄게 낮습니다. 범위는 ±47인데 값 대부분은 0.5 근처라서, 한 칸(약 0.26)이 보통 값의 절반입니다.
- 어텐션 내부 계산(q, k, v, 점수, softmax)은 uint8로 바꿔도 거의 그대로입니다.
- 0층은 x 범위가 ±0.4로 작아서 통째 uint8로도 괜찮았습니다. **층이 깊어질수록 residual이 커진다**는 것과 맞습니다.
- 같은 3층을 채널별 양자화(pcq)로 바꿔도 0.9404 → 0.9425로 거의 그대로였습니다. 가중치 문제가 아니라 activation(중간값) 문제라는 뜻입니다.
- **결론:** residual 세 개가 NB 안에 있지 않도록 자르면 된다 → 4장의 분할.

---

## 4. 어떻게 나눴나

### 4.1 나누는 단위: 층마다 NB 2개

| 모델 | 층 | NB 개수 | 이름 |
|---|---|---|---|
| HCX SEED 0.5B | 24 | 48 | `L00a` (0층 어텐션), `L00m` (0층 MLP), … `L23m` |
| Qwen2.5 0.5B | 24 | 48 | 같음 |
| Kanana-2-o 1.3B | 32 | 64 | 같음 |

**경계(어디서 자르는지):** 그림 1-2에서 초록 상자 두 개의 테두리입니다.

- **어텐션 NB에 들어가는 것:** q·k·v 행렬 곱 → (q/k 정규화가 있는 모델은 그것) → RoPE 회전 → 새 k·v를 과거 k·v 뒤에 붙임 → 점수 → 마스크 더하기 → softmax → v 가중합 → o 행렬 곱
- **MLP NB에 들어가는 것:** gate·up 행렬 곱 → SiLU → 곱 → down 행렬 곱
- **CPU에 남는 것:** 임베딩 표 조회, 층 앞 RMSNorm 두 번, residual 덧셈 두 번, RoPE용 cos·sin 표, 마스크 만들기, KV를 다음 호출 입력 버퍼에 써 넣기, 마지막 RMSNorm, lm_head, argmax

### 4.2 왜 하필 그 자리에서 나눴나

1. **값의 범위가 다른 곳을 경계로 삼았습니다.**
   - residual stream x: 중앙값 0.5, 특정 칸 ±47 (Kanana 3층 실측). 8비트에 담으면 뭉개집니다.
   - RMSNorm을 지난 h: 크기가 1 근처로 고르게 맞춰짐. 8비트에 잘 담깁니다.
   - 그래서 **"RMSNorm을 지난 값"이 NB 입력이 되도록** 잘랐습니다. NB 출력(어텐션 출력, MLP 출력)도 x보다 범위가 좁고, 그것을 x에 더하는 일은 CPU fp32가 합니다.
2. **어텐션과 MLP는 필요한 정밀도가 다릅니다.**
   - 어텐션 내부는 uint8로도 cos 0.9999 이상이었습니다(E10).
   - MLP 출력은 massive activation 때문에 int16이 필요했습니다(E13, 5.2절).
   - 한 NB 안에서는 정밀도를 하나만 고를 수 있어서(Acuity `--hybrid`가 고장), 둘을 나눠야 각각 다른 정밀도를 줄 수 있습니다. 어텐션까지 int16으로 하면 어텐션이 4~5배 느려지고, Kanana(1.3B)는 NB 총량 상한(약 1.8GB)도 넘깁니다(1.82GB, E13).
3. **블록마다 PC와 비교할 수 있게 됩니다.** NB 하나의 입력과 출력을 PC 원본과 바로 비교할 수 있어서, 어느 층의 어느 부분이 나쁜지 숫자로 바로 보입니다. 통짜에서는 불가능했습니다.
4. **NB가 작아져서 도구 버그를 덜 밟습니다.** 블록 하나의 그래프는 수십 개 연산뿐이라 Acuity import·export가 안정적이고 빠릅니다(블록 하나 약 1~2분, 8개 병렬).
5. **나누는 대가가 작습니다.** CPU와 NPU가 같은 메모리를 쓰므로 왕복 비용은 "정수로 바꿔 쓰기 + 캐시 비우기 + 호출"뿐입니다. HCX 실측으로 토큰 4개 처리 한 번(48번 호출)에 NPU 약 240ms, CPU 계산 약 16ms입니다(7장).

### 4.3 무엇으로 나눴나: 그래프를 손으로 짜는 파이썬 스크립트

**`torch.onnx.export`를 쓰지 않았습니다.** HuggingFace 모델을 그대로 내보내면 동적 모양, Acuity가 모르는 연산, 우리가 원치 않는 위치(RMSNorm 포함 등)까지 딸려 옵니다. 대신 **PyTorch로 원본 가중치만 읽고, ONNX 그래프는 `onnx.helper`로 연산을 하나씩 직접 만들었습니다.**

| 파일 | 역할 |
|---|---|
| `M5_kanana/scripts/make_block_onnx.py` | 그래프 빌더 클래스 `G`. `linear`(MatMul + 전치 가중치 상수), `rms`(Mul → ReduceMean `axes=[-1]` → Add ε → Sqrt → Reciprocal → Mul) 등 |
| `M5_kanana/scripts/make_split_onnx.py` | `build_mlp()` (MLP 그래프), `save()` (opset 11, ir_version 7로 저장 + `onnx.checker` 검사 + ONNX Runtime 세션 반환) |
| `M5_kanana/scripts/make_prefill_onnx.py` | `build_att_T()` (T토큰 어텐션 그래프), `build_mlp_T()` |
| `M5_kanana/scripts/port/make_board.py` | 모델 공통 진입점. HF 모델 로드 → 층마다 ONNX 2개 + calib + 검증, host.bin, 평가용 파일 전부 생성 |
| `M5_kanana/scripts/hcx/make_hcx_board.py` | HCX 첫 이식 때 쓴 버전 (`make_board.py`가 이것을 일반화함) |

**그래프를 짤 때 지킨 규칙 (7~12월 실패에서 나온 것):**

- **opset 11**로 저장 (Acuity 6.12가 안정적으로 읽는 버전)
- ReduceMean은 항상 `axes=[-1]` (2.2절 축 버그)
- Cos, LayerNorm, Gelu 연산을 쓰지 않음 (E1에서 import 실패). RoPE의 cos·sin은 **입력으로 받음**
- 모든 텐서 맨 앞에 크기 1인 축을 둠 (Acuity가 0번 축을 batch로 보고 1로 고정하기 때문)
- 모든 모양을 숫자로 고정 (static shape)
- KV 캐시를 그래프 안에 두지 않고 **입력(past_k, past_v)과 출력(k_new, v_new)으로 뺌**
- 가중치는 그래프 상수(initializer)로 박음 → Acuity가 가중치도 같이 양자화

**HCX 어텐션 그래프를 연산 순서대로 (`build_att_T`, T=4, 문맥 128):**

```
h [1,4,1024]
 ├─ MatMul Wq → Reshape [1,4,16,128] → (q_norm: HCX는 없음 → 그대로) → RoPE → q
 ├─ MatMul Wk → Reshape [1,4,8,128]  → (k_norm 없음)             → RoPE → k → Transpose → k_new [1,8,4,128]  (출력)
 └─ MatMul Wv → Reshape [1,4,8,128]                                     → Transpose → v_new [1,8,4,128]  (출력)
K = Concat(past_k [1,8,124,128], k_new) → [1,8,128,128]
V = Concat(past_v, v_new)
q → Transpose → Reshape [1,8,8,128]          (GQA: q 머리 2개씩 묶어 k 머리 하나와 계산)
score = MatMul(q, Kᵀ) × (1/√128) → Reshape [1,16,4,128] + mask [1,1,4,128]
p = Softmax(score, 마지막 축)
o = MatMul(p, V) → Transpose·Reshape [1,4,2048] → MatMul Wo → o [1,4,1024]  (출력)

RoPE(t) = Concat( t₁·cos − t₂·sin ,  t₂·cos + t₁·sin )     (t₁, t₂ = 마지막 축 앞 절반, 뒤 절반)
```

**HCX MLP 그래프:**

```
hh [1,4,1024] → MatMul W_gate → g [1,4,4096]
              → MatMul W_up   → u [1,4,4096]
s = g × Sigmoid(g)            (SiLU를 Mul + Sigmoid로 풀어 씀)
d = MatMul(s × u, W_down) → [1,4,1024]  (출력)
```

**모델마다 다른 점을 흡수한 방법 (`make_board.py`):**

| 차이 | 처리 |
|---|---|
| Qwen2.5는 q·k·v에 bias(더하는 상수)가 있음 | `linear` 뒤에 Add 노드를 붙임 (`CURB`) |
| Kanana·Qwen3.5는 q/k에 RMSNorm이 있고 HCX·Qwen2.5는 없음 | 있으면 RMSNorm 노드, 없으면 그대로 통과 |
| EOS(끝 토큰) 번호가 모델마다 다름 | generation_config와 `<|im_end|>`, `<|endofturn|>` 등을 모아 host.bin 머리에 기록 |
| RoPE theta가 다름 | config에서 읽어 cos·sin 표 계산 |
| 임베딩 = lm_head 공유가 아니면 | 지원 안 함 (assert). 세 모델 모두 공유라 문제없음 |

### 4.4 NB 하나의 입력과 출력 (HCX 기준, T=4, 문맥 128)

| NB | 입력 | 모양 | 뜻 |
|---|---|---|---|
| 어텐션 | `h` | [1, 4, 1024] | RMSNorm을 지난 토큰 4개 |
| | `cos`, `sin` | [1, 4, 1, 64] | 각 토큰 위치의 회전 각도 표 (head_dim 절반) |
| | `past_k`, `past_v` | [1, 8, 124, 128] | 앞 토큰들의 k, v (KV 캐시). 124 = 128 − 4 |
| | `mask` | [1, 1, 4, 128] | 볼 칸 0, 가릴 칸 큰 음수 |
| | 출력 `o` | [1, 4, 1024] | 어텐션 결과 (x에 더할 값) |
| | 출력 `k_new`, `v_new` | [1, 8, 4, 128] | 이번 4토큰의 k, v (CPU가 past에 써 넣음) |
| MLP | `hh` | [1, 4, 1024] | RMSNorm을 지난 x1 |
| | 출력 `d` | [1, 4, 1024] | MLP 결과 (x1에 더할 값) |

<figure>
<svg role="img" aria-label="어텐션 NB의 past_k 버퍼는 124칸이다. 앞 3칸은 시작할 때 고정 앞부분의 fp32 K로 채우고, 처리마다 새로 계산한 k를 다음 칸에 써 넣는다. 이번에 넣는 4토큰의 k는 버퍼가 아니라 NB 안에서 맨 뒤 4칸에 붙는다" viewBox="0 0 960 250" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<text x="150" y="22" fill="currentColor" stroke="none" font-size="12">past_k 입력 버퍼 (124칸, 칸 하나 = 토큰 하나의 k: 8머리 × 128)</text>
<text x="790" y="22" fill="currentColor" stroke="none" font-size="12">k_new (NB 안에서 붙음)</text>
<text x="20" y="53" fill="currentColor" stroke="none" font-size="11">시작</text>
<rect x="150" y="36" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="180" y="36" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="210" y="36" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="240" y="36" width="26" height="24"/>
<rect x="270" y="36" width="26" height="24"/>
<rect x="300" y="36" width="26" height="24"/>
<rect x="330" y="36" width="26" height="24"/>
<rect x="360" y="36" width="26" height="24"/>
<rect x="390" y="36" width="26" height="24"/>
<rect x="420" y="36" width="26" height="24"/>
<rect x="450" y="36" width="26" height="24"/>
<rect x="480" y="36" width="26" height="24"/>
<rect x="510" y="36" width="26" height="24"/>
<rect x="540" y="36" width="26" height="24"/>
<rect x="570" y="36" width="26" height="24"/>
<rect x="600" y="36" width="26" height="24"/>
<rect x="630" y="36" width="26" height="24"/>
<rect x="660" y="36" width="26" height="24"/>
<rect x="690" y="36" width="26" height="24"/>
<rect x="720" y="36" width="26" height="24"/>
<text x="760" y="53" fill="currentColor" stroke="none" font-size="12">…</text>
<rect x="790" y="36" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="826" y="36" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="862" y="36" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="898" y="36" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<text x="20" y="93" fill="currentColor" stroke="none" font-size="11">입력 처리 후</text>
<rect x="150" y="76" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="180" y="76" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="210" y="76" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="240" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="270" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="300" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="330" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="360" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="390" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="420" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="450" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="480" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="510" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="540" y="76" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="570" y="76" width="26" height="24"/>
<rect x="600" y="76" width="26" height="24"/>
<rect x="630" y="76" width="26" height="24"/>
<rect x="660" y="76" width="26" height="24"/>
<rect x="690" y="76" width="26" height="24"/>
<rect x="720" y="76" width="26" height="24"/>
<text x="760" y="93" fill="currentColor" stroke="none" font-size="12">…</text>
<rect x="790" y="76" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="826" y="76" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="862" y="76" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="898" y="76" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<text x="20" y="133" fill="currentColor" stroke="none" font-size="11">생성 1번 후(예)</text>
<rect x="150" y="116" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="180" y="116" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="210" y="116" width="26" height="24" style="fill:currentColor;fill-opacity:.25"/>
<rect x="240" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="270" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="300" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="330" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="360" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="390" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="420" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="450" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="480" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="510" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="540" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="570" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="600" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="630" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="660" y="116" width="26" height="24" style="fill:#00a862;fill-opacity:.35;stroke:#00a862"/>
<rect x="690" y="116" width="26" height="24"/>
<rect x="720" y="116" width="26" height="24"/>
<text x="760" y="133" fill="currentColor" stroke="none" font-size="12">…</text>
<rect x="790" y="116" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="826" y="116" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="862" y="116" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<rect x="898" y="116" width="32" height="24" style="stroke:#c62828;stroke-width:2"/>
<text x="150" y="172" fill="currentColor" stroke="none" font-size="11">회색 = 고정 앞부분 3칸 (host.bin의 fp32 K를 정수로 써 둠) · 초록 = 처리할 때마다 CPU가 k_new를 받아 써 넣은 칸 · 빈칸 = 마스크로 가림</text>
<text x="150" y="192" fill="currentColor" stroke="none" font-size="11">빨강 = 이번 호출의 4토큰. NB 안에서 Concat(past_k, k_new)로 128칸이 되고, 마스크가 "자기보다 뒤"를 가림</text>
<text x="150" y="216" fill="currentColor" stroke="none" font-size="11">추측 초안이 틀려 버린 칸은 다음 호출에서 덮어씀. 문맥 128 = past 124 + 새 4 → 질문 + 답이 약 120토큰을 넘으면 멈춤</text>
</svg>
<figcaption>그림 4-1. KV 캐시가 어텐션 NB 입력 버퍼 안에서 채워지는 순서 (HCX, 칸 수는 일부만 그림).</figcaption>
</figure>

**마스크가 어떻게 생겼나 (예: 앞에 10토큰이 있고, 새 토큰 4개를 넣을 때):**

```
칸 번호:      0 … 9 | 10 … 123 | 124 125 126 127
                past 부분          | 새 토큰 4칸 (k_new 자리)
새 토큰 0행:  0 … 0 | −30 … −30 | 0   −30 −30 −30     ← 자기 자신까지만 봄
새 토큰 1행:  0 … 0 | −30 … −30 | 0   0   −30 −30
새 토큰 2행:  0 … 0 | −30 … −30 | 0   0   0   −30
새 토큰 3행:  0 … 0 | −30 … −30 | 0   0   0   0
```

- 왼쪽 0~9: 이미 저장된 과거 10토큰 → 봄(0)
- 10~123: 아직 비어 있는 KV 칸 → 가림
- 124~127: 이번에 넣는 4토큰. **자기보다 뒤 토큰은 가림**(미래를 보면 안 되므로)
- "−30"은 softmax 뒤 e^(−30) ≈ 10⁻¹³이라 사실상 0입니다. 더 큰 음수(−1e9)를 쓰지 않는 이유: mask도 uint8로 양자화되는데, −1e9를 담으면 범위가 터져 0과 −30을 구분 못 합니다. `make_board.py`는 층마다 `min(−30, floor(calib 행별 최대 점수 중 가장 작은 값 − 30))`을 마스크 값으로 기록합니다. 보통은 −30이고, 점수가 크게 음수인 층만 더 낮아집니다. 실행기는 `KMASKCLIP=1`이면 −1e9를 넣되 NB마다 calib된 mask 최솟값으로 잘라서 씁니다.

### 4.5 생성 직후 검증: 내가 짠 그래프가 원본과 같은가

ONNX를 만들자마자, 양자화 전에 **ONNX Runtime(fp32)으로 돌려서 HuggingFace 원본의 다음 층 입력과 비교합니다** (`make_board.py`의 `onnx_vs_hf_worst_cos`).

```
CPU fp32로 흉내 낸 한 층:
  x1 = x + ATT_onnx(rms(x))
  y  = x1 + MLP_onnx(rms(x1))
→ y 를 HF 원본의 (L+1)층 입력과 비교, calib 창 전체 중 최악 cos 기록
```

- HCX: 24층 모두 최악 cos **1.000000** (E19)
- Kanana: numpy 재구현과 HF 비교 greedy 100%, logits cos 0.99999999992 (E10)
- 4토큰 그래프는 검증된 1토큰 그래프와 행마다 다시 비교했습니다(`make_prefill_onnx.py` `one_layer`).
- **이 단계가 0.9999 이상(사실상 1.0)이 아니면 양자화로 넘어가지 않습니다.** 2.2절 축 버그의 교훈입니다.

---

## 5. 무엇을 어떻게 보존했나

양자화로 잃는 것을 줄이려고 쓴 방법 여섯 가지입니다. 하나씩, "무엇이 문제였고 → 무엇을 했고 → 얼마나 나아졌는지" 순서로 적습니다.

### 5.1 fp32로 남긴 계산 (CPU)

| 계산 | 왜 fp32로 남겼나 | 비용 (HCX, 보드) |
|---|---|---|
| 임베딩 조회 | 표에서 한 줄 꺼내기뿐. 계산이 없음. 표는 fp16(2바이트)으로 저장해 메모리 절반 | 거의 0 |
| RMSNorm (층당 2번 + 마지막 1번) | 입력 x가 ±47까지 튐. 제곱·평균·제곱근·나눗셈은 정수에 불리 | 4토큰 처리당 CPU 약 16ms에 포함 |
| residual 덧셈 (층당 2번) | x 자체가 범위가 넓은 값. 여기서 정수로 바꾸면 모든 층에 오차가 누적 | 위에 포함 |
| RoPE cos·sin 표 | 위치마다 고정된 값. PC에서 미리 계산해 host.bin에 저장 | 0 (표 조회) |
| lm_head | logits ±60, 어휘 11만 개. 1등과 2등의 차이가 작아 정수로 하면 순위가 뒤바뀜 (2.2 ⑤) | 토큰당 약 24ms |

**lm_head를 빠르게 하는 방법 (`kanana_runner.c`의 `lm_argmax`):**

1. 시작할 때 임베딩 표를 줄마다 **int8로 한 번 변환**해 둡니다(줄마다 scale 하나).
2. 토큰마다 hidden도 int8로 바꾸고, ARM CPU의 `sdot` 명령(int8 4개를 한 번에 곱해 더함)으로 어휘 11만 개 점수를 빠르게 계산합니다. 여러 스레드로 나눕니다.
3. 점수 **상위 8개 후보만** 골라서, 원래 fp16 임베딩과 fp32 hidden으로 **정확하게 다시 채점**합니다.
4. 그중 최고점이 다음 토큰입니다.

- 결과: lm_head 116ms → 34ms(Kanana), 정확한 fp32 계산과 argmax가 같았습니다(E11).
- "어림 계산으로 후보를 추리고 → 정확 계산으로 최종 결정"하는 방식이라, 8등 안에 정답이 들기만 하면 결과가 fp32와 같습니다.

### 5.2 정밀도 배정: 어텐션 uint8, MLP int16

**문제 (E13, Kanana, 12/12):** 시스템 프롬프트를 고친 뒤에도 PC와 같은 답이 45/220뿐이었습니다. 블록마다 PC와 비교해 보니:

- **' 수' 토큰**(그리고 공백, 마침표, 숫자, 줄바꿈 토큰)에서 MLP 출력이 L12 566, L13 595, L29 −542, L30 −648까지 튀었습니다.
- 그런데 calib(Acuity 기본 20개)으로 잡힌 범위는 ±10이었습니다 → 566이 **18로 잘림** (그 블록 cos 0.667).
- "할 수 있습니다"의 "수"가 자주 나오는데 그 자리에서 문장이 끊기는 이유가 이것이었습니다. 시스템 프롬프트 없이 돌리면 220문장 중 110개가 "할 수⏎"에서 끊겼습니다.

**대안 비교 (보드 실측, Kanana, 르엘 220):**

| 대안 | 결과 | 판정 | 왜 |
|---|---|---|---|
| uint8을 튀는 값이 든 calib으로 다시 양자화 | 체인 일치 63% | ✗ | 범위 ±600 → 한 칸 4.7 → 보통 값 전부 뭉개짐 (그림 1-3 위) |
| 평소 uint8, 잘림이 생기면 그 층만 int16 NB로 다시 계산 | TF 86.3%, 같은 답 43 | ✗ | uint8은 잘림이 없을 때도 오차가 있어 폴백만으로 부족. NB 총량 1.80GB로 불안정 |
| 어텐션·MLP 전부 int16 | NB 1.82GB → 로드 중 멈춤 | ✗ | 메모리 상한 발견 |
| MLP 17층만 int16 | 체인 80.6% | ✗ | 튀는 층이 고르게 퍼져 있음 |
| **MLP 32개 전부 int16 + calib2 (288개)** | TF 86.9 → **92.5%**, 같은 답 45 → **90/220**, 블록 cos 32층 모두 **1.0000** | ✓ | int16 한 칸 0.031이라 600도 담고 0.5도 삶 |

**대가:** NPU 시간이 토큰당 370ms → 772ms로 2배가 됐습니다. 이후 4토큰 일괄 처리(7장)로 속도를 되찾았습니다.

**그 뒤 정밀도를 다시 줄여 보려는 시도 (E14):**

| 구성 | TF | 토큰당 | 같은 답 |
|---|---|---|---|
| B1: MLP 13층은 uint8로 되돌림 | 89.3% | 628ms | 69 |
| m16 (MLP 전부 int16) | 92.5% | 800ms | 90 |
| B2: 어텐션까지 전부 int16 | 93.4% | 1,115ms | 101 |

정밀도 조합으로는 속도를 크게 못 되찾아서, MLP 전부 int16을 표준으로 정했습니다.

**모델별 최종 배정:**

| 모델 | 어텐션 | MLP | 근거 |
|---|---|---|---|
| HCX 0.5B | uint8 (24개) | int16 (24개) | 보드 TF 99.3% |
| Qwen2.5 0.5B | **int16 (24개)** | int16 (24개) | 어텐션 uint8이면 TF 63% → int16으로 86.5% (E20). Qwen은 KV 머리가 2개뿐이라 머리 하나가 많은 정보를 들고 있어 더 민감한 것으로 추정 |
| Kanana 1.3B | uint8 (L09, L12, L30, L31만 int16) | int16 (32개) | NB 총량 1.49GB 안에서 민감한 층만 int16 |

### 5.3 calib: 어떤 입력으로, 몇 개를, 어떻게 만들었나

**만드는 순서 (`make_board.py`):**

1. **발화 고르기:** 파인튜닝 학습 발화(`M6_candidates/work/sft/train.json`)에서 무작위 40개 (`--nseq 40`, seed 3). HCX v4는 이전 스크립트 `make_hcx_board.py`로 만들어 train.json 32개 + 숫자 보강 데이터(train_digits1200.json) 8개를 썼습니다. 이 발화들은 처음부터 **르엘 220과 비슷한 문장을 제거한** 것입니다(정규화 완전일치 + 글자 bigram 자카드 0.5 이상 제거, 19,116개 중 10,545개 제거).
2. **모델 자신의 답 붙이기:** 각 발화를 채팅 형식으로 만들고, PC에서 그 모델이 greedy로 답 40토큰을 만들어 뒤에 붙입니다. 답을 만드는 동안 들어오는 값까지 calib에 들어가게 하려는 것입니다.
3. **모든 층의 hidden 저장:** PC fp32로 한 번 돌려 층마다 입력 x를 저장합니다(`output_hidden_states=True`).
4. **창(window) 깔기:** 문장마다 고정 앞부분 다음부터 **6토큰 간격**으로 4토큰 창을 만듭니다. 시작 위치를 문장마다 조금씩 어긋나게 해서(`PFX + i % 6`), 전체적으로 모든 위치를 덮습니다.
5. **창마다 NB 입력을 그대로 만들기:** 그 창의 h(RMSNorm 후), cos·sin, past_k·past_v(앞 토큰들의 실제 k, v), mask를 실제 보드 실행과 똑같은 모양으로 만들어 `.npy`로 저장합니다. MLP는 어텐션을 fp32로 실제로 통과시킨 뒤의 hh를 저장합니다.
6. 파일 목록을 `calib/dataset_abs.txt`에 적고, Acuity quantize에 `--iterations <창 개수>`로 넘깁니다. **Acuity 기본값 20개가 아니라 창 전부를 씁니다.**

| 모델 | calib 창 수 (ITER) |
|---|---|
| HCX 파인튜닝 v4 | 183 |
| HCX 파인튜닝 v6b | 168 |
| Qwen2.5 파인튜닝 | 222 |
| Qwen2.5 원본 | 363 |
| Kanana (calib2, 1토큰) | 288 (르엘 제외 48문장 × 6위치) |
| Kanana (4토큰) | 96 |

<figure>
<svg role="img" aria-label="calib 창은 문장마다 고정 앞부분 다음부터 6토큰 간격으로 4토큰씩 잡는다. 문장마다 시작점을 한 칸씩 밀어서 전체적으로 모든 위치를 덮는다" viewBox="0 0 960 200" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<text x="20" y="24" fill="currentColor" stroke="none" font-size="13" font-weight="700">문장 하나 = [고정 앞부분 3토큰] [발화 ~10토큰] [모델 답 40토큰]</text>
<g font-size="11">
<rect x="20" y="44" width="36" height="26" style="fill:currentColor;fill-opacity:.15"/><text x="38" y="61" text-anchor="middle" fill="currentColor" stroke="none">PFX</text>
<rect x="56" y="44" width="880" height="26"/>
<rect x="56" y="44" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="128" y="44" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="200" y="44" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="272" y="44" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="344" y="44" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<text x="660" y="61" text-anchor="middle" fill="currentColor" stroke="none">… 문장 끝까지 6칸마다 4칸 창</text>
<text x="20" y="38" fill="currentColor" stroke="none" font-size="11">문장 0</text>
<text x="20" y="112" fill="currentColor" stroke="none" font-size="11">문장 1</text>
<rect x="20" y="118" width="36" height="26" style="fill:currentColor;fill-opacity:.15"/>
<rect x="56" y="118" width="880" height="26"/>
<rect x="68" y="118" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="140" y="118" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="212" y="118" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<rect x="284" y="118" width="48" height="26" style="stroke:#00a862;stroke-width:2"/>
<text x="660" y="135" text-anchor="middle" fill="currentColor" stroke="none">시작점 한 칸 밀림 (PFX + 1)</text>
</g>
<text x="20" y="178" fill="currentColor" stroke="none" font-size="12">초록 창 하나 = calib 샘플 하나 = NB 입력 6개(h, cos, sin, past_k, past_v, mask) 한 세트 · 40문장 × 문장당 약 5~9창 = 168~363개</text>
</svg>
<figcaption>그림 5-1. calib 창 배치. 창을 문장 전체에 깔아야 "몇 번째 위치인지"에 따른 값의 차이까지 범위에 들어간다.</figcaption>
</figure>

**왜 이렇게까지 했나 (E16의 교훈):** Kanana 4토큰 NB는 처음에 문장마다 창 2개(입력 직후, 답 끝)만 썼습니다. TF가 92.5% → 91.2%로 떨어졌고, 나중에 범위만 1토큰 calib 값으로 덮어써 봤지만 오히려 나빠졌습니다(0.897 → 0.884). "범위를 사후에 고치지 말고 처음부터 calib이 모든 위치를 덮게 하라"가 결론이었고, HCX에 처음부터 적용해 TF 99.3%가 나왔습니다(다만 이 효과만 따로 떼어 비교한 통제 실험은 없습니다).

### 5.4 고정 앞부분을 fp32로 미리 계산 (attention sink 대응)

**문제 (E9, Qwen3.5):** 문장 맨 앞 토큰(`<|im_start|>`)에서 hidden이 4.2인데 calib 범위는 ±0.9였습니다. 어텐션은 이 첫 토큰에 점수를 몰아주는 습관이 있습니다(attention sink). 이 토큰의 k, v가 잘리면 모든 뒤 토큰의 어텐션이 흔들립니다.

**해결:** 채팅 형식 때문에 **모든 질문이 같은 토큰들로 시작합니다**(`<|im_start|>user\n` 등). 이 공통 앞부분의 k, v를 **PC에서 fp32로 한 번 계산해 host.bin에 저장**하고, 보드는 계산하지 않고 그대로 씁니다.

- `make_board.py`는 르엘 220개 프롬프트의 공통 앞부분 길이(PFX)를 자동으로 찾습니다. HCX 3토큰, Qwen2.5 24토큰(Qwen 기본 시스템 문장 포함), Kanana + 시스템 프롬프트 112토큰.
- 결과: Qwen3.5 24층 체인 다음 토큰 일치 72.5% → **83.3%** (E9).
- 덤: 그만큼 보드에서 계산할 토큰이 줄어 TTFT가 짧아집니다. Kanana 시스템 프롬프트 112토큰을 매번 계산하지 않는 것이 이 덕분입니다.

### 5.5 NB 총량 상한 지키기

- 실측: 보드 한 프로세스의 NB 총량이 **1.80GB는 불안정, 1.82GB·1.87GB는 로드 중 segfault**(E13).
- 그래서 **약 1.8GB 미만**(1.49GB는 정상, 1.80GB는 불안정, 1.82GB는 로드 실패)으로 정밀도를 배정합니다. HCX 0.59GB, Qwen2.5 0.56GB(어텐션도 int16이지만 모델 폭이 작음), Kanana 1.49GB (각각 NB 폴더 실측 크기).
- Kanana는 4토큰 NB와 1토큰 NB를 함께 올리면 이 상한을 넘어서, 4토큰 세트 하나만 쓰고 생성 때도 4토큰 NB를 씁니다(E15). HCX는 두 세트를 함께 올려도 약 1.38GB로 상한 안이지만, 같은 실행기를 써서 4토큰 세트 하나로 통일했습니다(7.3절).

### 5.6 다른 방법으로 보존을 시도했다가 버린 것

| 시도 | 결과 | 기록 |
|---|---|---|
| SmoothQuant (튀는 값을 가중치로 옮기기) | uint8에서 0/32, 효과 없음 | E4 |
| 채널별 치우침·배율 보정 | 첫 토큰만 회복, 여러 토큰에서 무너짐 | E7 |
| hidden 자르기 [−50, 50] | 더 나빠짐 | E7 |
| T=4 범위 사후 패치 | 0.897 → 0.884 (악화) | E16 |
| uint8 + 잘림 시 int16 폴백 | TF 86.3% (m16보다 나쁨) | E13 |
| int4, perchannel int8 | Acuity 버그 / 효과 없음 | E10 |
| w4a16 (가중치만 4비트, 계산은 실수) | NPU는 실수 계산이 느려 이득 없음 | M5 README 보류 |

---

## 6. NB로 어떻게 바꿨나: Acuity 명령 전부

### 6.1 전체 흐름

<figure>
<svg role="img" aria-label="블록 하나마다 block.onnx와 calib 파일이 Acuity import, inputmeta 생성과 수정, quantize, export 네 단계를 거쳐 network_binary.nb가 된다. 48개 블록을 8개씩 병렬로 처리한다" viewBox="0 0 960 230" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="10" y="50" width="130" height="70" rx="6"/><text x="75" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">block.onnx</text><text x="75" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">+ calib/*.npy</text><text x="75" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="10">(make_board.py)</text>
<line x1="140" y1="85" x2="170" y2="85" marker-end="url(#a6)"/>
<rect x="170" y="50" width="140" height="70" rx="6"/><text x="240" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="12" font-weight="700">① import</text><text x="240" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">blk.json (그래프)</text><text x="240" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">blk.data (가중치)</text>
<line x1="310" y1="85" x2="340" y2="85" marker-end="url(#a6)"/>
<rect x="340" y="50" width="150" height="70" rx="6"/><text x="415" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="12" font-weight="700">② inputmeta</text><text x="415" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">생성 후 3곳 수정</text><text x="415" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(calib 경로 등)</text>
<line x1="490" y1="85" x2="520" y2="85" marker-end="url(#a6)"/>
<rect x="520" y="50" width="160" height="70" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="600" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="12" font-weight="700">③ quantize</text><text x="600" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">calib 전부 넣어 범위 측정</text><text x="600" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">blk_uint8.quantize</text>
<line x1="680" y1="85" x2="710" y2="85" marker-end="url(#a6)"/>
<rect x="710" y="50" width="130" height="70" rx="6"/><text x="775" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="12" font-weight="700">④ export</text><text x="775" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">VivanteIDE로</text><text x="775" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">컴파일</text>
<line x1="840" y1="85" x2="870" y2="85" marker-end="url(#a6)"/>
<rect x="870" y="50" width="80" height="70" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="910" y="80" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">network_</text><text x="910" y="96" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">binary.nb</text>
<text x="480" y="160" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">전부 Docker t527-npu:v1.2 안에서 실행 · 블록 하나 = build_block.sh 한 번 · 48개를 xargs -P 8로 8개씩 병렬</text>
<text x="480" y="182" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">HCX 48개 약 8분 · 결과 로그: work/chain/logs/&lt;세트&gt;_&lt;블록&gt;_&lt;정밀도&gt;.log</text>
<text x="480" y="210" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">어텐션 블록은 uint8로, MLP 블록은 int16으로 ③④를 실행 (build_all.sh가 블록 이름 끝 a/m으로 정함)</text>
</svg>
<figcaption>그림 6-1. 블록 하나가 NB가 되는 네 단계. 스크립트는 <code>M5_kanana/scripts/build_block.sh</code>, <code>acuity.sh</code>, <code>port/build_all.sh</code>.</figcaption>
</figure>

### 6.2 단계별 실제 명령 (`M5_kanana/scripts/acuity.sh`에 있는 그대로)

공통 실행 환경:

```bash
docker run --rm -e ONNXROOT \
  -v $M5:/m5 \
  -v /home/nsbb/travail/T527/acuity-toolkit-binary-6.12.0:/acuity612:ro \
  -v /home/nsbb/VeriSilicon/VivanteIDE5.7.2:/vivante57:ro \
  -w $ONNXROOT/<블록> t527-npu:v1.2 bash -c "..."
# Acuity 명령 앞에 항상:
export LD_LIBRARY_PATH=/acuity612/bin/lib:/acuity612/bin/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

`LD_LIBRARY_PATH`를 빼면 import에서 `IndexError: list index out of range`가 납니다(STT 때부터 겪은 오류).

**① import: ONNX → Acuity 내부 형식**

```bash
/acuity612/bin/pegasus import onnx --model block.onnx --output-model blk.json --output-data blk.data
```

- `blk.json`: 연산 그래프(Acuity 형식), `blk.data`: 가중치

**② inputmeta 생성과 수정**

```bash
/acuity612/bin/pegasus generate inputmeta --model blk.json --input-meta-output blk_inputmeta.yml
# 그다음 자동 생성된 파일 3곳을 고침 (build_block.sh의 sed):
#   - path: dataset.txt           →  - path: <블록>/calib/dataset_abs.txt
#   category: image               →  category: undefined
#   reverse_channel: true         →  reverse_channel: false
```

- Acuity는 기본적으로 입력을 **이미지**로 가정합니다. 이미지가 아닌 입력에 `reverse_channel: true`(RGB ↔ BGR 뒤집기)가 남아 있으면 입력 채널 순서가 뒤집혀 들어갑니다. STT 때 이 설정으로 오디오가 망가진 적이 있습니다.
- 실제 파일 모양 (Qwen2.5 0층 어텐션):

```yaml
input_meta:
  databases:
  - path: /m5/work/chain/onnx_qwen25pf4/L00a/calib/dataset_abs.txt
    type: TEXT
    ports:
    - lid: h_57
      category: undefined
      dtype: float32
      layout: nchw
      shape: [1, 4, 896]
      fitting: scale
      preprocess:
        reverse_channel: false
        scale: 1.0
    - lid: cos_58
      ...
```

- `dataset_abs.txt` 한 줄 = calib 샘플 하나 = 입력 6개의 `.npy` 경로를 공백으로 나열 (`s000_h.npy s000_cos.npy s000_sin.npy s000_past_k.npy s000_past_v.npy s000_mask.npy`). 입력 순서는 ONNX 입력 순서와 같아야 합니다.

**③ quantize: 범위 측정과 scale 결정**

```bash
# 어텐션 블록 (uint8)
pegasus quantize --model blk.json --model-data blk.data --device CPU \
  --with-input-meta blk_inputmeta.yml --rebuild-all \
  --model-quantize blk_uint8.quantize \
  --quantizer asymmetric_affine --qtype uint8 --algorithm kl_divergence \
  --batch-size 1 --iterations $ITER

# MLP 블록 (int16)
pegasus quantize ... --model-quantize blk_int16.quantize \
  --quantizer dynamic_fixed_point --qtype int16 --algorithm kl_divergence \
  --batch-size 1 --iterations $ITER
```

| 인자 | 값 | 뜻과 이유 |
|---|---|---|
| `--device CPU` | CPU | 범위 측정용 추론을 PC CPU에서 |
| `--rebuild-all` | | 이전 .quantize 파일을 무시하고 처음부터 |
| `--quantizer` | `asymmetric_affine` / `dynamic_fixed_point` | uint8은 zero point 있는 방식, int16은 소수점 위치 방식 (1.5절). int16은 이것만 지원 |
| `--qtype` | `uint8` / `int16` | 비트 수 |
| `--algorithm` | `kl_divergence` | 범위 결정 방법 (1.6절). min-max(`normal`)는 7월에 cos −0.27로 더 나빴음 |
| `--batch-size` | 1 | 한 번에 calib 샘플 1개 |
| `--iterations` | `$ITER` (168~363) | **calib 샘플 몇 개를 쓸지.** 기본 20. `make_board.py`가 만든 창 개수를 `meta.json`에서 읽어 넘김 |

**결과 파일 `blk_uint8.quantize`** 에는 텐서마다 범위와 scale이 적힙니다. HCX v6b 12층의 실제 값:

| 블록 | 텐서 | 모양 | 정밀도 | 측정 범위 | scale / fl | zero point |
|---|---|---|---|---|---|---|
| L12a | 입력 h | [1,4,1024] | u8 | −16.87 ~ 11.98 | 0.1131 | 149 |
| L12a | 입력 cos | [1,4,1,64] | u8 | −1.0 ~ 1.0 | 0.00784 | 128 |
| L12a | 입력 past_k | [1,8,124,128] | u8 | −10.78 ~ 11.50 | 0.0874 | 123 |
| L12a | 입력 past_v | [1,8,124,128] | u8 | −2.92 ~ 2.92 | 0.0229 | 128 |
| L12a | 입력 mask | [1,1,4,128] | u8 | −30 ~ 0 | 0.1176 | 255 |
| L12a | 출력 o | [1,4,1024] | u8 | −0.56 ~ 1.00 | 0.00613 | 92 |
| L12m | 입력 hh | [1,4,1024] | i16 | −6.35 ~ 5.08 | fl 12 (한 칸 0.00024) | — |
| L12m | 출력 d | [1,4,1024] | i16 | −2.12 ~ 0.54 | fl 13 (한 칸 0.00012) | — |

읽는 법:

- mask는 −30 ~ 0이라 scale 0.1176, zero point 255입니다. 0 → 정수 255, −30 → 정수 0. 두 값이 정확히 표현됩니다(4.4절에서 −1e9를 안 쓰는 이유).
- 어텐션 출력 o의 범위는 −0.56 ~ 1.0으로 좁습니다. 이것을 CPU가 실수로 되돌려 x에 더합니다. x 자체(±수십)는 정수로 안 바뀝니다.
- MLP 입력 hh는 int16 fl 12라서 한 칸이 0.00024입니다. uint8이었다면 범위 11.4 / 255 = 한 칸 0.045였을 것입니다(185배 거침).

**④ export: NB 컴파일**

```bash
VSIM=/vivante57/cmdtools/vsimulator; COMMON=/vivante57/cmdtools/common
export REAL_GCC=/usr/bin/gcc VIVANTE_VIP_HOME=/vivante57 VIVANTE_SDK_DIR=$VSIM
export LD_LIBRARY_PATH=/acuity612/bin/lib:/acuity612/bin/lib/x86_64-linux-gnu:$VSIM/lib:$COMMON/lib:$VSIM/lib/x64_linux:$VSIM/lib/x64_linux/vsim:$LD_LIBRARY_PATH
export EXTRALFLAGS="-Wl,--disable-new-dtags -Wl,-rpath,$VSIM/lib -Wl,-rpath,$COMMON/lib -Wl,-rpath,$VSIM/lib/x64_linux -Wl,-rpath,$VSIM/lib/x64_linux/vsim"
cd /acuity612/bin && ./pegasus export ovxlib \
  --model <블록>/blk.json --model-data <블록>/blk.data \
  --dtype quantized --model-quantize <블록>/blk_uint8.quantize \
  --with-input-meta <블록>/blk_inputmeta.yml \
  --pack-nbg-unify --optimize VIP9000NANOSI_PLUS_PID0X10000016 \
  --viv-sdk $VSIM --target-ide-project linux64 --batch-size 1 \
  --output-path <블록>/wksp_uint8/
```

| 인자 | 뜻 |
|---|---|
| `--dtype quantized` + `--model-quantize` | ③에서 만든 scale로 가중치와 계산을 정수화 |
| `--pack-nbg-unify` | 보드에서 바로 읽는 NB 하나로 묶음. 결과는 `wksp_uint8_nbg_unify/network_binary.nb` |
| `--optimize VIP9000NANOSI_PLUS_PID0X10000016` | **T527 NPU의 정확한 제품 번호.** 틀리면 보드에서 `create network failed` |
| `--viv-sdk`, 환경변수 4개 | VivanteIDE 컴파일러 위치. 하나라도 빠지면 `Fatal model compilation error: 512` |
| `--target-ide-project linux64` | 같이 생성되는 예제 C 코드의 형식 (우리는 안 씀) |

결과 폴더에는 `network_binary.nb`(NB 본체)와 `nbg_meta.json`(입출력 이름·모양·scale)이 생깁니다. HCX v6b 12층 실측 크기: 어텐션 NB 4.8MB, MLP NB 20.0MB.

### 6.3 모델 하나 전체를 한 번에 (`port/build_all.sh`)

```bash
NAME=hcx6b ./port/build_all.sh                  # 어텐션 전부 uint8, MLP 전부 int16
ATT16="00 01 … 23" NAME=qwen25 ./port/build_all.sh   # 어텐션도 int16로 할 층 번호 지정
```

- `work/<NAME>/board_pf4/meta.json`에서 층 수(NL)와 calib 개수(ITER)를 읽습니다.
- `L00a uint8`, `L00m int16`, … 한 줄씩 만들어 `xargs -P 8`로 `build_block.sh`를 8개씩 병렬 실행합니다.
- 블록마다 `L12a uint8 OK 4798080` 또는 `L12a FAIL`이 찍힙니다. FAIL이면 `work/chain/logs/`의 로그를 봅니다.

### 6.4 보드에 올릴 묶음 만들기 (`port/stage.py`)

```bash
python3 port/stage.py hcx6b 4     # → /data/local/tmp/hcx6b_pf4 로 adb push
```

- NB 48개를 `nb/L00a_uint8.nb`, `nb/L00m_int16.nb` 이름으로 모읍니다.
- 블록마다 `nbg_meta.json`을 읽어 **입력·출력 순서**를 기록한 `blocks.txt`를 만듭니다. Acuity가 입력 순서를 바꿔 놓는 경우가 있어서, 실행기는 이름(h, cos, sin, past_k, past_v, mask)이 아닌 이 표의 역할 번호로 버퍼를 찾습니다.
  ```
  L00a nb/L00a_uint8.nb 6 0 1 2 3 4 5 3 0 1 2
  L00m nb/L00m_int16.nb 1 0 1 0
  ```
  (블록 이름, 파일, 입력 개수와 각 역할, 출력 개수와 각 역할)
- 함께 올리는 파일:

| 파일 | 크기 (HCX) | 내용 |
|---|---|---|
| `nb/*.nb` | 0.59GB (48개) | NPU 블록 |
| `host.bin` | 229MB | 머리(어휘 수, D, 층 수, 문맥, PFX, head_dim, KV 머리 수, ε, EOS), 마지막 Norm 가중치, 층별 Norm 가중치 2종, RoPE cos·sin 표, 고정 앞부분 K/V (fp32), 임베딩 표 (fp16, 110,592 × 1024 = 226MB) |
| `prompts_leel.bin` | 작음 | 르엘 220 프롬프트 토큰 (평가용) |
| `tf.bin` | 작음 | 프롬프트 + PC FP32 정답 토큰 (TF 측정용) |
| `draft.bin` | 작음 | 추측 초안용 답 문장 모음: 르엘이 아닌 학습 발화 300개에 PC에서 그 모델이 낸 답 (7.3절) |

---

## 7. 보드에서 어떻게 돌리나: C 실행기

### 7.1 시작할 때 (한 번)

`M5_kanana/scripts/board/kanana_runner.c` (이름은 Kanana지만 세 모델 공통, 539줄). NDK clang으로 컴파일하고 VIPLite(`libVIPlite.so`, `libVIPuser.so`)를 링크합니다.

1. `host.bin`을 읽어 모델 크기, Norm 가중치, RoPE 표, 고정 앞부분 K/V, fp16 임베딩을 메모리에 올립니다.
2. 임베딩 표를 줄마다 int8로 바꿔 lm_head 후보 추리기용 사본을 만듭니다.
3. **NB 48개를 전부 메모리에 올리고 준비시킵니다** (`vip_create_network` + `vip_prepare_network`). 이후 생성 중에는 NB를 내리거나 다시 올리지 않습니다. HCX 로드 실측 약 2초(로그 "loaded 48 NBs").
4. NB마다 입력·출력 버퍼를 만들고, 각 버퍼의 정밀도(uint8/int16)·scale·zero point·fl을 VIPLite에 물어 저장합니다(`query`).
5. 고정 앞부분 K/V(fp32)를 각 어텐션 NB의 `past_k`, `past_v` 입력 버퍼 앞칸에 정수로 바꿔 써 둡니다.

### 7.2 토큰 4개를 처리하는 한 번 (`stepT`)

<figure>
<svg role="img" aria-label="한 번의 처리에서 CPU는 임베딩을 꺼내고, 층마다 RMSNorm 후 정수로 바꿔 어텐션 NB 입력에 쓰고, NPU가 어텐션을 계산하면 결과를 실수로 되돌려 더하고 새 k v를 KV 버퍼에 쓰고, 다시 RMSNorm 후 MLP NB를 부르고 결과를 더한다. 이를 24층 반복한 뒤 lm_head로 다음 토큰을 고른다" viewBox="0 0 960 400" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<text x="230" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-size="14" font-weight="700">CPU (fp32)</text>
<text x="760" y="24" text-anchor="middle" fill="currentColor" stroke="none" font-size="14" font-weight="700">NPU (정수)</text>
<line x1="500" y1="40" x2="500" y2="350" stroke-dasharray="2 4"/>
<text x="500" y="34" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">공유 DRAM</text>
<rect x="40" y="44" width="380" height="30" rx="5"/><text x="230" y="64" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">토큰 4개 → fp16 임베딩 꺼냄 → X [4 × 1024]</text>
<rect x="40" y="92" width="380" height="44" rx="5"/><text x="230" y="110" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">h = RMSNorm(X) → 정수로 바꿔 ATT 입력 버퍼에 씀</text><text x="230" y="127" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">+ cos·sin 표, 마스크 채움 · 버퍼 flush</text>
<line x1="420" y1="114" x2="580" y2="114" marker-end="url(#a7)"/>
<rect x="580" y="92" width="360" height="44" rx="5" style="stroke:#00a862;stroke-width:2"/><text x="760" y="119" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">L·a 어텐션 NB 실행 (uint8)</text>
<line x1="580" y1="156" x2="420" y2="156" marker-end="url(#a7)"/>
<rect x="40" y="144" width="380" height="58" rx="5"/><text x="230" y="163" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">o를 실수로 되돌려 X += o</text><text x="230" y="180" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">k_new, v_new를 실수로 → 같은 NB의 past_k/v</text><text x="230" y="195" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">버퍼 해당 위치에 정수로 써 넣음 (= KV 캐시)</text>
<rect x="40" y="214" width="380" height="30" rx="5"/><text x="230" y="234" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">hh = RMSNorm(X) → int16으로 MLP 입력에 씀</text>
<line x1="420" y1="229" x2="580" y2="229" marker-end="url(#a7)"/>
<rect x="580" y="214" width="360" height="30" rx="5" style="stroke:#00a862;stroke-width:2"/><text x="760" y="234" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">L·m MLP NB 실행 (int16)</text>
<line x1="580" y1="262" x2="420" y2="262" marker-end="url(#a7)"/>
<rect x="40" y="252" width="380" height="30" rx="5"/><text x="230" y="272" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">d를 실수로 되돌려 X += d</text>
<path d="M38 276 C 24 276, 24 112, 38 112" marker-end="url(#a7)"/>
<text x="4" y="196" fill="currentColor" stroke="none" font-size="11">×24</text>
<rect x="40" y="304" width="380" height="44" rx="5" style="stroke:#00a862"/><text x="230" y="322" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">마지막 RMSNorm → lm_head (int8 후보 8개</text><text x="230" y="339" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">→ fp16 재채점) → argmax = 다음 토큰</text>
<text x="480" y="378" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">HCX 실측: 한 번(48호출) NPU 약 240ms + CPU 약 16ms, lm_head 행 하나당 약 24ms · 데이터 복사 없이 같은 메모리를 번갈아 씀</text>
</svg>
<figcaption>그림 7-1. 토큰 4개를 한 번에 처리하는 과정(stepT). CPU와 NPU가 층마다 두 번씩 번갈아 일한다.</figcaption>
</figure>

**"정수로 바꿔 쓴다", "실수로 되돌린다"의 실제 코드 (`qstore`, `dqload`):**

```c
// uint8 버퍼에 쓰기: NB가 알려 준 scale, zero point로
v = round(x / scale) + zp;  if (v < 0) v = 0;  if (v > 255) v = 255;   // 잘린 개수도 셈
// int16 버퍼에 쓰기: fl로
v = round(x * 2^fl);  clamp(−32768, 32767)
// 읽기 (되돌리기)
x = (q − zp) * scale     또는     x = q / 2^fl
```

**왕복이 많은데 느리지 않나?** 한 번 처리에 CPU ↔ NPU 왕복이 48번(24층 × 2) 있습니다. 하지만 같은 DRAM을 쓰기 때문에 실제로 하는 일은 "정수로 변환해 쓰기 → 캐시 flush → NPU 실행 → 캐시 invalidate → 읽기"입니다. 실측으로 CPU 쪽 일 전체가 약 16ms, NPU가 약 240ms라서 왕복 비용은 작습니다.

### 7.3 4토큰 일괄 처리와 추측 검증

**왜 4토큰인가:** NPU 호출 한 번에는 고정 비용이 있습니다. 16토큰 NB 한 번이 1토큰 NB 16번보다 4.9~6.4배 빨랐습니다(E15). 그런데 Kanana는 1토큰 NB 세트와 다토큰 NB 세트를 함께 올리면 메모리 상한(약 1.8GB)을 넘었습니다. 그래서 **4토큰 NB 한 세트로 입력 처리와 생성을 모두** 합니다.

- **입력 처리(prefill):** 질문 토큰을 4개씩 넣습니다. 14토큰 질문이면 (고정 앞부분 3개 제외) 약 3번.
- **생성(decode):** 한 번에 실제 토큰은 1개만 확정됩니다. 남는 3칸이 아까우니 **추측 초안**을 넣습니다.

**prompt-lookup 추측 검증 (`draft`, 실행기 330~347줄):**

```
지금까지 확정: "거 | 실 | ␣조 | 명을 | ␣켜"
초안 찾기: 마지막 토큰들("명을 ␣켜")이 앞에서 나온 적 있나?
   → 질문, 지금까지의 답, 또는 draft.bin(전형적인 답 문장 모음)에서 찾음
   → draft.bin의 "…명을 ␣켜 ␣드 렸습니다 ." 에서 뒤 3토큰을 초안으로: "␣드", "렸습니다", "."
NB 한 번에 넣음: [ "␣켜"(확정) | "␣드" | "렸습니다" | "." ]
NB 결과로 각 칸의 다음 토큰을 확인:
   "␣켜" 다음 = "␣드" ✓        → 채택
   "␣드" 다음 = "렸습니다" ✓    → 채택
   "렸습니다" 다음 = "." ✓      → 채택
   "." 다음 = <|im_end|>        → 이것도 새로 얻음
→ 한 번에 4토큰 진행 (추측 없으면 1토큰)
```
(설명용 예시입니다. 실제 이 문장에서 처리마다 몇 개가 채택됐는지는 기록하지 않았고, 합계 5개 채택만 기록돼 있습니다. 7.4절)

- 초안이 틀리면 틀린 칸부터 버립니다. 버린 칸의 KV는 마스크로 가려지고 다음에 덮어써집니다.
- **결과가 바뀌지 않습니다(원리상):** 채택 기준이 "NB가 직접 고른 토큰과 같은가"라서, 초안이 없을 때와 같은 답이 나와야 합니다. 실측으로는 4칸 일괄 계산과 1칸 계산의 미세한 수치 차이 때문에 Qwen 파인튜닝 220문장 중 1문장, Qwen 원본 10문장이 달라졌습니다(E22).
- 초안 수락률: HCX 파인튜닝 52%, Kanana 28%. 파인튜닝으로 답 형식이 일정해지면 초안이 잘 맞습니다.
- 효과 (HCX): 문장당 4.82초 → 2.98초 (220문장 평균, E19)

### 7.4 한 문장을 처음부터 끝까지 따라가기 ("거실 조명 켜 줘", HCX 파인튜닝 v4, 보드 실측)

<figure>
<svg role="img" aria-label="거실 조명 켜 줘 한 문장은 고정 앞부분 3토큰을 미리 계산해 두고, 나머지 11토큰을 4토큰 NB 세 번으로 처리해 0.84초에 첫 토큰을 내고, 이후 네 번의 처리에서 추측 초안 5개가 채택되어 총 9토큰을 2.05초에 만든다" viewBox="0 0 960 250" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<text x="20" y="22" fill="currentColor" stroke="none" font-size="13" font-weight="700">입력 14토큰</text>
<rect x="20" y="34" width="90" height="34" rx="4" style="fill:currentColor;fill-opacity:.12"/><text x="65" y="56" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">앞 3토큰</text>
<rect x="114" y="34" width="120" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="174" y="56" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 1 (4토큰)</text>
<rect x="238" y="34" width="120" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="298" y="56" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 2 (4토큰)</text>
<rect x="362" y="34" width="100" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="412" y="56" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 3 (3토큰)</text>
<text x="65" y="88" text-anchor="middle" fill="currentColor" stroke="none" font-size="10">PC에서 fp32로</text><text x="65" y="101" text-anchor="middle" fill="currentColor" stroke="none" font-size="10">미리 계산 (0초)</text>
<text x="288" y="92" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">입력 처리 = TTFT 0.84초 → 첫 토큰 "거"</text>
<line x1="20" y1="124" x2="940" y2="124" stroke-dasharray="2 4"/>
<text x="20" y="150" fill="currentColor" stroke="none" font-size="13" font-weight="700">생성: 처리 4번, 한 번에 실제 1토큰 + 초안 최대 3토큰</text>
<rect x="20" y="162" width="200" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="120" y="184" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 4</text>
<rect x="226" y="162" width="200" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="326" y="184" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 5</text>
<rect x="432" y="162" width="200" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="532" y="184" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 6</text>
<rect x="638" y="162" width="200" height="34" rx="4" style="stroke:#00a862;stroke-width:2"/><text x="738" y="184" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">처리 7</text>
<text x="480" y="222" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">초안 5개 채택 → 4번 처리로 8토큰 ("실 조명을 켜 드렸습니다." + 끝 토큰) · 생성 1.21초</text>
<text x="480" y="242" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">총 2.05초, 9토큰, 처리 7번 = NB 호출 336번 (7 × 48)</text>
</svg>
<figcaption>그림 7-2. 한 문장의 실제 처리 순서. 추측 검증이 없었다면 생성에 처리 8번이 필요했다.</figcaption>
</figure>

실행기 출력 마지막 줄 `E 9 2.049 7 5 14 0.842` 의 뜻: 답 9토큰, 총 2.049초, 처리 7번, 초안 채택 5개, 입력 14토큰, 입력 처리 0.842초.

| 구간 | 내용 | 시간 |
|---|---|---|
| 고정 앞부분 | `<|im_start|>user⏎` 3토큰의 K/V는 host.bin에 이미 있음 | 0 |
| 입력 처리 | 나머지 11토큰을 4 + 4 + 3으로 세 번 처리. 마지막 행의 lm_head로 첫 토큰 "거" | 0.842초 (TTFT) |
| 생성 | 처리 4번. 매번 [확정 토큰 + 초안 3개]를 넣고, NB 결과와 초안이 맞는 만큼 채택. 초안 5개가 맞음 | 1.207초 |
| 합계 | "거실 조명을 켜 드렸습니다." + 끝 토큰 = 9토큰 | 2.049초 |
| 생성 TPS | (9 − 1) ÷ (2.049 − 0.842) | 6.6 |

### 7.5 시간이 어디에 쓰이나 (HCX 파인튜닝 v4, 보드 실측)

| 구간 | 시간 |
|---|---|
| NB 48개 로드 | 약 2초 (앱 시작 시 한 번) |
| 4토큰 처리 한 번의 NPU | 약 240ms (어텐션 24개 + MLP 24개) |
| 4토큰 처리 한 번의 CPU (Norm, 덧셈, 변환) | 약 16ms |
| lm_head (행 하나) | 약 24ms |
| 4토큰 처리 한 번 전체 (NPU + CPU + lm_head) | 약 0.3초 (E19 실측 0.298초) |
| TTFT (220문장 평균) | 1.03초 (0.62~1.92) |
| 생성 TPS (220문장 평균) | 7.2 |
| "거실 조명 켜 줘" → "거실 조명을 켜 드렸습니다." | TTFT 0.84초, 총 2.05초 |
| 실행 메모리 | 716MB |

---

## 8. 양자화가 잘 됐는지 어떻게 재나

### 8.1 지표 네 가지와 언제 쓰나

<figure>
<svg role="img" aria-label="검증은 작은 단위에서 큰 단위로 네 단계다: 블록 하나의 cos, 다음 토큰 일치 TF, 자유 생성 완전 일치, 답 품질 규칙 점수. 앞 단계를 통과해야 다음 단계로 간다" viewBox="0 0 960 170" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="a8" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="10" y="30" width="210" height="96" rx="8"/><text x="115" y="54" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">① 블록 cos</text><text x="115" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">NB 하나 출력 vs PC</text><text x="115" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">어디가 나쁜지 찾을 때</text><text x="115" y="112" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">목표 0.99 이상</text>
<line x1="220" y1="78" x2="250" y2="78" marker-end="url(#a8)"/>
<rect x="250" y="30" width="210" height="96" rx="8"/><text x="355" y="54" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">② TF</text><text x="355" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">정답 토큰을 넣어 주며</text><text x="355" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">다음 토큰 일치 비율</text><text x="355" y="112" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">양자화 손실만 봄</text>
<line x1="460" y1="78" x2="490" y2="78" marker-end="url(#a8)"/>
<rect x="490" y="30" width="210" height="96" rx="8" style="stroke:#00a862;stroke-width:2"/><text x="595" y="54" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">③ 자유 생성 일치</text><text x="595" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">보드가 스스로 만든 답</text><text x="595" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">= PC 답 (토큰까지)?</text><text x="595" y="112" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">오차 누적까지 봄</text>
<line x1="700" y1="78" x2="730" y2="78" marker-end="url(#a8)"/>
<rect x="730" y="30" width="220" height="96" rx="8"/><text x="840" y="54" text-anchor="middle" fill="currentColor" stroke="none" font-size="13" font-weight="700">④ 답 품질</text><text x="840" y="76" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">월패드 규칙에 맞는가</text><text x="840" y="94" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">(지어내지 않음, 처리함)</text><text x="840" y="112" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">모델 자체 실력</text>
<text x="480" y="156" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">①~③은 "PC 원본과 같은가"(양자화 품질), ④는 "답이 맞는가"(모델 품질). 둘은 다른 질문이다.</text>
</svg>
<figcaption>그림 8-1. 검증 지표 네 단계. 양자화 품질을 볼 때는 ③을 가장 믿는다.</figcaption>
</figure>

| 지표 | 계산 | 장점 | 한계 |
|---|---|---|---|
| ① 블록 Δcos | 블록 하나에 같은 입력을 넣고, 출력(또는 y − x)을 PC와 cos 비교 | 어느 층이 나쁜지 바로 보임 | 층마다 0.99여도 24층이 쌓이면 나빠질 수 있음 |
| ② TF (teacher forcing) | 프롬프트 + PC 정답을 넣고, 각 위치에서 보드 argmax가 정답 다음 토큰과 같은 비율 (실행기 `KTF=1`) | 문장 길이 영향이 적고 빠름 | 한 번 틀리면 뒤가 달라지는 효과(오차 누적)를 못 봄 |
| ③ 자유 생성 완전 일치 | 보드가 스스로 만든 답이 같은 모델 PC FP32 greedy 답과 토큰까지 같은 문장 수 | 실제 사용과 같음. 가장 엄격 | 답이 길수록 불리 (원본 모델은 답 평균 57토큰이라 0에 가까움) |
| ③' 공통 앞부분 비율 | 보드 답과 PC 답이 처음 갈라지기 전까지 길이 비율 | 길이 영향 보정 | — |
| ④ 규칙 점수 | 정보 질문에 지어내지 않음, 제어 요청에 "처리했다", 상태 질문에 "확인할 수 없다" 비율 | 사용자가 느끼는 품질 | 양자화 손실과 모델 실력이 섞임 |

**TF 1~2%p 차이가 자유 생성에서는 크게 벌어집니다** (E22):

| 모델 (보드) | TF | 자유 생성 완전 일치 | 공통 앞부분 | 처음 갈라지는 위치 (중앙값) |
|---|---|---|---|---|
| HCX 파인튜닝 v4 | 99.3% | 194/220 (88.2%) | 93.9% | 8토큰째 |
| Qwen2.5 파인튜닝 | 97.3% | 134/220 (60.9%) | 72.8% | 5토큰째 |
| Qwen2.5 원본 | 86.5% | 0/220 | 17.3% | — |

그래서 **최종 판단은 ③으로** 합니다. ②만 보면 HCX와 Qwen이 비슷해 보이지만 ③에서는 194 대 134입니다.

### 8.2 측정할 때 지킨 것

- 비교 기준은 **같은 모델의 PC FP32 greedy 답**입니다(`make_board.py`가 `fp32ref.json`으로 미리 만듦). 프롬프트 토큰도 보드와 완전히 같게 만듭니다(`prompts_leel.bin`).
- 평가 문장(르엘 220)은 calib, 파인튜닝 학습, 초안 corpus 어디에도 넣지 않았습니다.
- PC 시뮬레이션 숫자(`pegasus inference`)는 참고만 하고, **결론은 보드 실측으로** 냅니다(2.2 ④: PC 25/32, 보드 0/32).
- 속도는 보드에서 220문장 전체로 재고, TTFT와 생성 TPS로 보고합니다.

### 8.3 최종 결과 (르엘 220, 보드)

| 구성 | 정밀도 | NB | TF | PC와 같은 답 | 답 품질 (정보·제어·상태) | TTFT | 생성 TPS |
|---|---|---|---|---|---|---|---|
| **HCX 0.5B 파인튜닝 v4** | ATT u8 · MLP i16 | 0.59GB | **99.3%** | **194/220** | 93·90·96% | 1.03초 | 7.2 |
| HCX 0.5B 파인튜닝 v6b | ATT u8 · MLP i16 | 0.59GB | 97.6% | 164/220 | 89·85·96% | — | — |
| Qwen2.5 0.5B 파인튜닝 | ATT i16 · MLP i16 | 0.56GB | 97.3% | 134/220 | 90·92·91% | 1.04초 | 7.9 |
| Kanana 1.3B + 시스템 프롬프트 | ATT u8(4층 i16) · MLP i16 | 1.49GB | 91.2% | 82/220 | 99·80·78% (PC) | 3.13초 | 1.8 |

---

## 9. 처음부터 다시 만드는 체크리스트

새 모델(Llama/Qwen2 계열 구조, 임베딩 = lm_head 공유)을 보드에 올리는 순서입니다. 명령의 세부는 `GUIDE_양자화_보드실행.md`에 있습니다.

| 단계 | 할 일 | 명령 / 파일 | 확인할 것 | 시간 (HCX) |
|---|---|---|---|---|
| 0 | 환경 확인 | Docker `qwen35-env:gpu`, `t527-npu:v1.2`, Acuity 6.12, VivanteIDE 5.7.2, adb | `docker images`, `adb devices` | — |
| 1 | 모델 구조 확인 | `config.json` | 층 수, D, 머리 수, head_dim, bias 여부, q/k norm 여부, tie_word_embeddings | 5분 |
| 2 | (선택) 파인튜닝 | `M6_candidates/scripts/sft_*.py` | 르엘과 겹치는 학습 문장 제거 | 2~5분 |
| 3 | 층별 ONNX + calib + host.bin | `docker run --gpus all … qwen35-env:gpu python3 make_board.py --name X --model …` | 로그의 층마다 `onnx_vs_hf_worst_cos`가 0.9999 이상, ITER 수 | 약 10분 |
| 4 | NB 빌드 | `NAME=X ./port/build_all.sh` (어텐션 int16이 필요하면 `ATT16=…`) | 블록마다 `OK`, `FAIL` 0개 | 약 8분 (48개) |
| 5 | 보드에 올리기 | `python3 port/stage.py X 4` | NB 총량 약 1.8GB 미만 | 1~2분 |
| 6 | 보드 측정 | `port/board_test.sh X <토크나이저 경로>` | TF, 자유 생성 일치, 문장당 시간 | 약 30분 |
| 7 | 판정 | `tf_tool.py score`, `agree.py`, 규칙 채점 | TF 97% 이상, 같은 답 비율 | — |

**문제가 생기면 이 순서로 의심합니다 (실제로 겪은 순서):**

1. **fp32 경로부터:** 3단계 cos가 0.9999 이상이 아니면 그래프를 잘못 짠 것입니다. 양자화 문제가 아닙니다.
2. **입력 순서와 설정:** `blocks.txt`의 역할 번호, inputmeta의 `reverse_channel: false`, calib 파일 줄의 입력 순서.
3. **calib:** ITER가 20(기본값)으로 들어가지 않았는지, 창이 모든 위치를 덮는지, 튀는 토큰(공백·마침표·숫자)이 들어 있는지.
4. **블록 cos로 범인 층 찾기:** 어느 층의 어텐션/MLP가 나쁜지 보고, 그 블록만 정밀도를 올림(`ATT16`).
5. **가짜 양자화:** PC에서 텐서 하나씩 uint8로 바꿔 보며 어느 텐서가 민감한지 찾음.
6. **메모리:** NB 총량이 약 1.8GB를 넘으면 로드 중 멈춤(1.82GB 실패).

**흔한 오류:**

| 증상 | 원인 | 해결 |
|---|---|---|
| import에서 `IndexError: list index out of range` | `LD_LIBRARY_PATH` 미설정 | Acuity lib 경로 export |
| export에서 `Fatal model compilation error: 512` | VivanteIDE 환경변수 누락 | `REAL_GCC`, `VIVANTE_VIP_HOME`, `VIVANTE_SDK_DIR`, `EXTRALFLAGS` 전부 |
| export에서 `Fatal 64768` | qbf16/fp32 등 지원 안 되는 정밀도, 또는 너무 큰 그래프 | uint8/int16만, 블록 단위로 |
| 보드 `create network failed` | `--optimize` 값이 틀림 | `VIP9000NANOSI_PLUS_PID0X10000016` |
| 보드 로드 중 segfault | NB 총량 1.8GB 이상 | int16 블록 줄이기 |
| 답이 특정 단어에서 끊김 ("할 수⏎") | MLP massive activation 잘림 | MLP int16 + calib 늘리기 |
| quantize에서 `ValueError … -30` | 큰 그래프의 Slice 크기 오계산 | 블록 그래프에 Slice를 쓰지 않음 |
| 모든 출력이 엉뚱 (fp32부터) | ReduceMean 축 | `axes=[-1]` |

---

## 10. 실패하고 버린 것 전부, 그리고 자주 받는 질문

### 10.1 시도했지만 안 된 것 (한 표로)

| 시기 | 시도 | 결과 | 이유 |
|---|---|---|---|
| 7/16 | 통짜 NB uint8 (SmolLM2) | 0/32 | 도구 축 버그 + 8비트 한계 |
| 7/16 | fp32 NB | 7.28초/토큰 | NPU가 실수 계산을 흉내 냄 |
| 7/20 | SmoothQuant + uint8 | 0/32 | 256칸 한계는 그대로 |
| 7/20 | int16 통짜 | PC 25/32, 보드 0/32 (포화 18%) | 보드와 PC 계산 차이 |
| 7/20 | qbf16 | export 실패 (Fatal 64768) | 도구 미지원 |
| 7/20 | `--MLE` | Acuity 내부 오류 | 도구 버그 |
| 7/20~8/11 | 채널별 보정, 자르기, 배율 조정 | 첫 토큰만 회복 | 오차 누적 |
| 12/11 | `--hybrid` (한 NB 안 혼합 정밀도) | TypeError | 도구 버그 → 그래프 분할로 대신 |
| 12/11 | 층 하나 = NB 하나 uint8 (Kanana) | L03 Δcos 0.940 | residual ±47 → 어텐션·MLP로 다시 나눔 |
| 12/11 | int4, perchannel int8 | 실패 / 효과 없음 | 도구 버그 / 원인이 채널 아닌 토큰 |
| 12/12 | uint8 + 튀는 calib | 63% | 한 칸이 너무 커짐 |
| 12/12 | uint8 + 잘림 시 int16 폴백 | TF 86.3% | m16보다 나쁨, 메모리 1.8GB |
| 12/12 | 어텐션·MLP 전부 int16 (Kanana) | 로드 중 멈춤 | NB 1.82GB |
| 12/14 | 4토큰 NB 범위 사후 패치 | 악화 | calib 창부터 넓혀야 |

### 10.2 자주 받는 질문

**Q. 양자화 코드를 직접 짰나요?**
아니요. 양자화(scale 결정, 가중치 정수화)는 전부 Acuity 6.12 `pegasus quantize`가 했습니다. 우리가 짠 것은 ① 모델을 블록으로 자르는 ONNX 그래프, ② calib 입력, ③ 보드에서 CPU 몫을 계산하고 NB를 부르는 C 실행기입니다.

**Q. int16이 정말 보드에서 도나요? 예전에 int16이 안 됐던 것 같은데요.**
LLM NB에서는 됩니다. HCX MLP int16 NB가 보드에서 52,752번, Qwen이 65,160번 오류 없이 돌았고 TF 99.3%·97.3%가 나왔습니다. 앱(APK) 안에서도 돌았습니다. 예전에 안 됐던 것은 Wav2Vec2(음성)입니다. VivanteIDE 5.7.2로 만든 NB는 `layer_norm` int16 셰이더 컴파일이 실패해 멈췄고, 5.8.2로 만든 NB는 실행은 됐지만 Softmax·Erf(GELU) int16 결과가 틀렸습니다(일치 1.2%). 우리 LLM NB 안에는 LayerNorm·GELU가 없습니다(RMSNorm은 CPU). int16으로 들어간 것은 행렬 곱, SiLU, RoPE 곱셈·덧셈, 그리고 Qwen2.5 어텐션의 Softmax이고, 모두 정상 동작했습니다(Qwen2.5 TF 97.3%). 실제 월패드 기기와 awnn 경로에서는 아직 확인하지 않았습니다.

**Q. CPU와 NPU가 데이터를 계속 주고받으면 느리지 않나요?**
같은 메모리를 쓰므로 복사가 없습니다. HCX 실측으로 4토큰 처리 한 번에 NPU 240ms, CPU 16ms입니다. 느린 쪽은 NPU 계산 자체입니다.

**Q. NB를 층마다 올렸다 내렸다 하나요?**
아니요. 시작할 때 48개(또는 64개)를 전부 올리고 끝날 때까지 둡니다. KV 캐시도 어텐션 NB의 입력 버퍼 안에 있습니다.

**Q. 어텐션도 int16으로 하면 더 정확하지 않나요?**
조금 더 정확합니다(Kanana TF 92.5 → 93.4%). 하지만 어텐션이 4~5배 느려지고, Kanana는 메모리 상한을 넘깁니다(HCX는 전부 int16이어도 약 0.8GB라 상한 안). HCX는 uint8로도 99.3%라 필요 없었고, Qwen2.5는 uint8이 63%라 int16을 썼습니다.

**Q. 왜 softmax는 NPU에서 해도 되나요?**
어텐션 안의 softmax는 입력(점수 + 마스크)이 HCX 12층 실측 −37.4 ~ 6.43 범위로 좁고, 출력이 0~1이라 uint8로 담기 좋습니다. 블록 cos 0.9999 이상으로 확인했습니다. 마지막 출력의 softmax(어휘 확률)는 계산하지 않습니다(argmax만 필요).

**Q. 더 큰 모델(3B, 7B)도 이렇게 되나요?**
NB 총량 상한(약 1.8GB) 때문에 1.3B(Kanana, 1.49GB)가 사실상 한계입니다. 속도도 Kanana가 1.8 TPS로 느렸습니다.

**Q. 이 방법의 출처를 한 줄로 말하면?**
"정수 행렬 곱만 NPU, 민감한 계산은 CPU"라는 mllm-NPU(ASPLOS'25) 류의 혼합 구조를, 우리 실험(lm_head 분리 → 층 분할 → 어텐션/MLP 분할)으로 T527과 Acuity 제약에 맞춘 것입니다.

---

## 부록 A. 용어 찾아보기

| 용어 | 절 |
|---|---|
| argmax, greedy | 1.1, 1.2 |
| attention sink | 1.7, 5.4 |
| calib, KL divergence, ITER | 1.6, 5.3, 6.2 |
| cos, Δcos | 1.8, 8.1 |
| dynamic fixed point, fl | 1.5, 6.2 |
| asymmetric affine, scale, zero point | 1.5, 6.2 |
| GQA | 1.3 |
| KV 캐시, past_k, past_v | 1.3, 4.4, 7.2 |
| lm_head, logits | 1.2, 5.1 |
| massive activation | 1.7, 5.2 |
| mask | 1.3, 4.4 |
| NB, Acuity, pegasus, VIPLite | 1.8, 6 |
| prefill, decode, TTFT, TPS | 1.4 |
| residual stream | 1.3, 4.2 |
| RMSNorm | 1.3 |
| RoPE | 1.3 |
| SiLU, SwiGLU, MLP | 1.3 |
| TF (teacher forcing) | 8.1 |
| 추측 검증 (prompt-lookup) | 7.3 |
| 가짜 양자화 (fake quantization) | 3.2, 3.3 |
| 직접 해 보는 실습 | 부록 C |

## 부록 B. 자료 위치

| 무엇 | 어디 |
|---|---|
| 실험 전체 기록 (E1~E26) | `t527-llm/EXPERIMENT_REPORT.md` |
| 따라 하기 명령 | `t527-llm/GUIDE_양자화_보드실행.md` |
| 7월 통짜 NB 기록 | `t527-llm/wiki/issues/*`, `wiki/techniques/*`, `wiki/models/smollm2-135m.md`, `qwen25-05b.md`, `CHANGELOG.md` v0.1~v0.11 |
| 외부 사례 조사 | `t527-llm/research_reference_npus.md`, `research_community.md`, `research_allwinner.md`, `research_verisilicon.md`, `research_korean_llm_quantization.md` |
| ONNX 그래프 빌더 | `M5_kanana/scripts/make_block_onnx.py`, `make_split_onnx.py`, `make_prefill_onnx.py` |
| 모델 공통 이식 | `M5_kanana/scripts/port/make_board.py`, `build_all.sh`, `stage.py`, `board_test.sh` |
| Acuity 호출 | `M5_kanana/scripts/acuity.sh`, `build_block.sh` |
| 보드 실행기 | `M5_kanana/scripts/board/kanana_runner.c` |
| 블록 결과물 예 | `M5_kanana/work/chain/onnx_hcx6bpf4/L12a/` (block.onnx, blk.json, blk_inputmeta.yml, blk_uint8.quantize, wksp_uint8_nbg_unify/). calib npy·blk.data·컴파일 중간 폴더는 12/17 용량 정리 때 지웠습니다. `make_board.py`와 `build_all.sh`를 다시 돌리면 생깁니다. |

## 부록 C. 직접 해 보기: 튀는 값 하나가 8비트를 망치는 것을 30초 만에 보기

`numpy`만 있으면 됩니다(프레임워크 불필요). 파일: `t527-llm/tools/toy_quant.py`

```python
import numpy as np
rng = np.random.default_rng(0)

def q_u8(v, lo, hi):                       # uint8 asymmetric affine 왕복
    sc = (hi - lo) / 255; zp = np.round(-lo / sc)
    return (np.clip(np.round(v / sc) + zp, 0, 255) - zp) * sc

def q_i16(v, amax):                        # int16 dynamic fixed point 왕복
    fl = int(np.floor(np.log2(32767 / amax)))
    return np.clip(np.round(v * 2**fl), -32768, 32767) / 2**fl, fl

def cos(a, b): return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

x = rng.normal(0, 0.5, 1024)               # 보통 값: 대부분 ±1
x_out = x.copy(); x_out[7] = 600.0         # 한 칸만 600으로 튐 (massive activation)
W = rng.normal(0, 0.03, (1024, 1024))

m = np.arange(1024) != 7                   # 튀는 칸을 뺀 "보통 값" 1023개
for name, v in (("고른 텐서", x), ("튀는 칸 1개", x_out)):
    a = q_u8(v, v.min(), v.max())          # 범위를 본 값 전체로 (넓게)
    b = q_u8(v, -3, 3)                     # 범위를 ±3으로 (좁게, 600은 잘림)
    c, fl = q_i16(v, np.abs(v).max())
    print(f"{name}")
    for t, z in (("uint8 넓게", a), ("uint8 좁게", b), (f"int16 fl={fl}", c)):
        print(f"  {t:12s} 보통 값 cos {cos(z[m], v[m]):.4f} | 튀는 칸 {z[7]:8.2f} (원래 {v[7]:.2f}) | 출력 W@x cos {cos(W@z, W@v):.4f}")
```

실행 결과 (`python3 tools/toy_quant.py`, 실제 출력):

```
고른 텐서
  uint8 넓게     보통 값 cos 1.0000 | 튀는 칸     0.48 (원래 0.47) | 출력 W@x cos 1.0000
  uint8 좁게     보통 값 cos 0.9999 | 튀는 칸     0.47 (원래 0.47) | 출력 W@x cos 0.9999
  int16 fl=14  보통 값 cos 1.0000 | 튀는 칸     0.47 (원래 0.47) | 출력 W@x cos 1.0000
튀는 칸 1개
  uint8 넓게     보통 값 cos 0.3961 | 튀는 칸   599.59 (원래 600.00) | 출력 W@x cos 0.9997
  uint8 좁게     보통 값 cos 0.9999 | 튀는 칸     2.99 (원래 600.00) | 출력 W@x cos 0.1613
  int16 fl=5   보통 값 cos 0.9998 | 튀는 칸   600.00 (원래 600.00) | 출력 W@x cos 1.0000
```

읽는 법:

- **고른 텐서**(값이 전부 ±1 근처)는 uint8로 바꿔도 거의 그대로입니다(cos 1.0000). CNN이나 어텐션 내부가 이런 경우입니다.
- **튀는 칸이 하나 있으면** uint8로는 둘 중 하나를 잃습니다.
  - 넓게 잡으면 600은 살지만(599.59), **나머지 1023개의 정보가 사라집니다**(보통 값 cos 0.40). 그런데 이 블록의 출력 cos는 0.9997로 멀쩡해 보입니다. 출력이 600짜리 칸 하나에 지배되기 때문입니다. **블록 하나의 cos만 보면 속기 쉽고**, 사라진 보통 값의 정보는 다음 층들에서 문제가 됩니다. 그래서 우리는 TF와 자유 생성 일치까지 봅니다(8장).
  - 좁게 잡으면 보통 값은 살지만(0.9999), 600이 2.99로 잘려 출력이 완전히 틀립니다(cos 0.16). Kanana에서 " 수" 토큰의 MLP 출력 566이 18로 잘려 문장이 끊긴 것이 이 경우입니다(5.2절).
- **int16**은 둘 다 지킵니다(보통 값 0.9998, 600.00, 출력 1.0000). 그래서 MLP를 int16으로 했습니다.

## 부록 D. 새 모델에 적용할 때 정밀도를 정하는 순서

<figure>
<svg role="img" aria-label="새 모델은 먼저 fp32 블록 그래프가 원본과 cos 1인지 확인하고, 어텐션 uint8 MLP int16 기본 구성으로 TF를 잰다. TF가 97% 미만이면 블록 cos가 낮은 어텐션 층만 int16으로 올리고, NB 총량이 약 1.8GB를 넘으면 모델이 이 칩에 너무 큰 것이다" viewBox="0 0 960 420" style="max-width:100%;height:auto;font-family:inherit" fill="none" stroke="currentColor">
<defs><marker id="ad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" stroke="none"/></marker></defs>
<rect x="300" y="10" width="360" height="40" rx="6"/><text x="480" y="35" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">make_board.py: 층마다 onnx_vs_hf_worst_cos</text>
<line x1="480" y1="50" x2="480" y2="74" marker-end="url(#ad)"/>
<rect x="330" y="74" width="300" height="40" rx="20"/><text x="480" y="99" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">0.9999 이상인가?</text>
<line x1="630" y1="94" x2="700" y2="94" marker-end="url(#ad)"/><text x="664" y="88" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">아니오</text>
<rect x="700" y="74" width="250" height="40" rx="6" style="stroke:#c62828"/><text x="825" y="92" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">그래프 오류: bias, q/k norm,</text><text x="825" y="107" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">RoPE 방식, 축부터 확인</text>
<line x1="480" y1="114" x2="480" y2="140" marker-end="url(#ad)"/><text x="494" y="132" fill="currentColor" stroke="none" font-size="11">예</text>
<rect x="280" y="140" width="400" height="40" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="480" y="165" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">기본: 어텐션 uint8 + MLP int16, calib 창 전부 → 보드 TF</text>
<line x1="480" y1="180" x2="480" y2="206" marker-end="url(#ad)"/>
<rect x="330" y="206" width="300" height="40" rx="20"/><text x="480" y="231" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">TF 97% 이상인가?</text>
<line x1="330" y1="226" x2="240" y2="226" marker-end="url(#ad)"/><text x="286" y="220" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">예</text>
<rect x="20" y="206" width="220" height="40" rx="6" style="stroke:#00a862;stroke-width:2"/><text x="130" y="224" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">자유 생성 일치·답 품질로</text><text x="130" y="239" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">최종 확인 (HCX 99.3%)</text>
<line x1="480" y1="246" x2="480" y2="272" marker-end="url(#ad)"/><text x="500" y="264" fill="currentColor" stroke="none" font-size="11">아니오</text>
<rect x="250" y="272" width="460" height="40" rx="6"/><text x="480" y="290" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">블록 cos·가짜 양자화로 나쁜 층 찾기 → 그 층 어텐션만 int16 (ATT16)</text><text x="480" y="305" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">Kanana: 4개 층 · Qwen2.5: 24개 전부 (uint8 TF 63%)</text>
<line x1="480" y1="312" x2="480" y2="338" marker-end="url(#ad)"/>
<rect x="330" y="338" width="300" height="40" rx="20"/><text x="480" y="363" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">NB 총량 약 1.8GB 미만인가?</text>
<line x1="630" y1="358" x2="700" y2="358" marker-end="url(#ad)"/><text x="664" y="352" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">아니오</text>
<rect x="700" y="338" width="250" height="40" rx="6" style="stroke:#c62828"/><text x="825" y="356" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">이 칩에 모델이 큼:</text><text x="825" y="371" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">int16 층 줄이거나 더 작은 모델</text>
<path d="M330 358 C 200 358, 200 300, 250 292" marker-end="url(#ad)"/><text x="210" y="336" text-anchor="middle" fill="currentColor" stroke="none" font-size="11">예 → 다시 TF</text>
<text x="480" y="410" text-anchor="middle" fill="currentColor" stroke="none" font-size="12">MLP를 uint8로 낮추는 것은 권하지 않음: Kanana에서 13층만 낮춰도 같은 답 90 → 69 (E14)</text>
</svg>
<figcaption>그림 D-1. 새 모델의 정밀도 배정 순서. 우리가 세 모델에서 실제로 밟은 경로를 일반화한 것이다.</figcaption>
</figure>

**모델 크기로 미리 가늠하기 (어텐션 uint8 + MLP int16 기준, 실측 비례 추정):**

- HCX 0.5B(층 24, D 1024, MLP 4096)는 NB 0.59GB, Kanana 1.3B(층 32, D 1280, MLP 5760, 어텐션 4층 int16)는 1.49GB였습니다.
- NB 크기는 대략 "층 수 × (어텐션 가중치 × 1바이트 + MLP 가중치 × 2바이트)"에 비례합니다. 실측 HCX 12층: 어텐션 NB 4.8MB(가중치 약 630만 개 × 1바이트 = 6.3MB), MLP NB 20.0MB(가중치 약 1,260만 개 × 2바이트 = 25MB). 둘 다 단순 계산보다 작아서, NB 안에서 가중치가 압축되는 것으로 추정합니다(확인 안 함).
- 그래서 1.3B보다 큰 모델(예: 3B)은 MLP를 int16으로 두면 상한 약 1.8GB를 넘을 가능성이 큽니다(추정, 해 보지 않음).
