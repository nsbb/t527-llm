# 월패드 VLM(사진 질문) 구조 정리 — 12-29

> 전체 정리는 [VLM_GGUF_REPORT.md](VLM_GGUF_REPORT.md)

Kanana-2-o 1.3B를 월패드 CPU에서 돌려 사진에 대해 묻고 답한다. 블록 분할도 NPU도 쓰지 않는다.

## 1. 모델이 두 개 도는가?

프로세스로 보면 두 개다. 다만 서로 다른 모델 두 개가 아니라, Kanana-2-o 하나를 이미지 부분과 텍스트 부분으로 나눠 각각 파일로 만든 것이다.

| | 이미지 인코더 | LLM |
|---|---|---|
| 원래 위치 | Kanana-2-o의 비전 부분 (`kanana2_o_vision`) | Kanana-2-o의 텍스트 부분 |
| 파일 | 단일 ONNX int8, 115MB (`vis_q8.onnx(.data)`) | 단일 GGUF Q8_0, 1.38GB (`model.gguf`, qwen3vl 구조 + YaRN) |
| 실행 | onnxruntime 1.32 (`libvisenc.so`) | llama.cpp (`libcpuchat.so`) |
| 언제 도나 | 사진을 고를 때 한 번 돌고 바로 끝남 | 앱이 켜져 있는 동안 계속 떠 있음 |
| 메모리 | 약 0.26GB, 도는 몇 초 동안만 | 약 1.42GB, 계속 |

흐름:
1. 🖼에서 사진을 고른다.
2. Java가 224px 그림을 pixel_values(196×1536)로 바꾼다.
3. 이미지 인코더가 임베딩 49×1280을 파일로 쓰고 끝난다(3~5초).
4. LLM 실행기가 그 파일을 읽는다(`I <파일>`).

두 개가 동시에 메모리에 올라가는 것은 사진을 고르는 몇 초뿐이다. 질문하고 답하는 동안에는 LLM 하나만 돈다.

이전 NPU 버전도 이미지 인코더 NB와 LLM 블록 NB로 나뉘어 있어 구조는 같았다.

## 2. 이미지 임베딩은 계속 갖고 있는가?

그렇다. 사진을 바꾸기 전까지 계속 갖고 있다.
- **임베딩 49×1280**: LLM 실행기 메모리(약 250KB, `cpu_chat.c`의 `g_img`)와 앱 캐시 파일 `emb_home<k>.f32` 두 곳에 있다.
- **사진 부분의 KV 캐시**: LLM이 사진 토큰 49개를 계산해 둔 결과다.

버려지는 때:
- **다른 사진을 고르면**: 임베딩을 새로 받고 KV도 비운다.
- **"사진 빼고 그냥 대화하기"를 누르면**: 다음 질문부터 사진 없는 프롬프트가 되어, 사진 부분 KV가 지워진다.

참고: 같은 사진을 다시 고르면 지금은 인코더를 또 돌린다(3~5초). 예시 사진이 고정이므로 캐시하거나 앱에 미리 넣어 두면 0초로 줄일 수 있다(아직 안 함).

## 3. 질문할 때마다 사진이 같이 들어가는가? — 사전 입력 프롬프트와 같은 방식

매 질문마다 프롬프트 맨 앞에 사진 임베딩이 들어가고, 앞부분은 미리 계산한 KV를 다시 쓴다.

```
user: [사진 임베딩 49개] 첫 질문 존댓말로 짧게 답해 주세요.
assistant: 첫 답
user: 두 번째 질문 존댓말로 짧게 답해 주세요.
assistant: (여기서 생성)
```

- 사진은 첫 질문 앞에 한 번만 들어가고, 뒤로 대화 기록이 이어진다.
- 앞부분(사진 + 이전 대화)은 지난번과 같으므로 KV를 그대로 쓰고, 새 질문만 계산한다.
- 월패드 실측: 사진 첫 질문 TTFT 4.4~5.0초, 같은 사진 다음 질문 TTFT 1.6초, 생성 2.9~3.1 TPS.

사전 입력 프롬프트와 다른 점:
- **들어가는 형태**: 글자 토큰은 단어표에서 임베딩을 꺼낸다. 사진은 이미지 인코더가 만든 임베딩을 이미지 토큰(128020) 자리에 직접 넣는다. LLM 입장에서는 둘 다 "토큰 49개짜리 앞부분"이다.
- **위치 번호(mRoPE)**: 사진 토큰 (행 r, 열 c)는 위치 (p, p+r, p+c)를 받는다. 사진 뒤 글자는 위치가 49가 아니라 7만 늘어난다.

## 4. 이미지 인코더는 왜 GGUF가 아니라 ONNX인가?

llama.cpp에 Kanana 비전 인코더 구조가 없기 때문이다. config와 llama.cpp 소스(커밋 1d113fe)로 확인했다.

- llama.cpp는 이미지 인코더(mmproj GGUF)를 미리 정해진 구조만 지원한다. 목록(`tools/mtmd`의 PROJECTOR_TYPE)은 Qwen2-VL, Qwen2.5-VL, Qwen3-VL 등이고 Kanana는 없다.
- Kanana-2-o 비전 인코더는 Qwen 계열과 다르다.

| 항목 | Kanana 비전 인코더 |
|---|---|
| 층수·폭 | 18층, 폭 512, MLP 768 |
| 헤드 | 16개 중 K/V 8개 (GQA), head 128 |
| q/k 정규화 | 있음 (RMSNorm) |
| 게이트 어텐션 | 있음: 출력 × sigmoid(gate) |
| MLP | SwiGLU |
| 정규화 | RMSNorm |
| 어텐션 종류 | 층마다 sliding(1024) / full 이 섞임. full 층은 YaRN(cos/sin ×1.369) |

- 반대로 Qwen 계열과 같은 부분도 있다: 2D RoPE, 패치 16, 위치 임베딩 48×48 보간, 2×2 병합 → 1280.
- LLM 쪽은 기존 Qwen3-VL 텍스트 구조와 거의 같아서, 메타데이터만 바꾸고 YaRN·sliding 몇 줄만 패치하면 됐다. 비전 쪽은 계산 그래프(C++)와 변환 스크립트를 새로 짜야 한다.
- ONNX는 PyTorch 모델을 그대로 내보내면 돼서 바로 됐다. 원본 대비 cos 0.988~0.999.

GGUF로 바꾸면 기대되는 점(추정): 실행기 하나로 합침, onnxruntime 36MB 불필요, 인코더 불러오는 시간 감소(지금 4.7초 중 약 3초가 불러오기). → 12-29 진행 시작.

### 12-29 결과: 이미지 인코더도 GGUF로 만듦
- llama.cpp(ggml)로 Kanana 비전 구조를 직접 짰다 (`M9_vlm/gguf/vis_gguf.h`, 변환 `kanana_vis_gguf.py`). LLM 실행기 안에서 계산하므로 프로세스 하나, onnxruntime 필요 없음.
- 정확도: f32는 HF 원본과 cos 1.0000(사실상 같음). int8(Q8_0, 116MB)은 0.984~0.999로 ONNX int8과 같은 수준.
- PC 18문항: 원본 인코더 답과 토큰까지 같은 답이 7/18 (ONNX int8은 5/18).
- 월패드 단독: 불러오기 0.17초 + 계산 2.0~2.4초 (ONNX 4.7초).
- 앱 v4(`llmchat_vlm4.apk`) + 설치 스크립트 준비됨. 월패드 앱에서 실측은 아직 (12-24 앱으로 되돌린 상태라 설치 여부 확인 후).

## 5. 설치 / 되돌리기 (Mac, 한 줄)

- VLM 앱 설치: `cd ~/llmdemo/vlm && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_install_vlm_app.sh` (자세히: `M8_wallpad_demo/INSTALL_VLM.md`)
- 12-24 데모 앱으로 되돌리기: `cd ~/llmdemo && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_restore_1224_app.sh`
  - `llmchat_demo.apk`(md5 71efbc4c…)와 원래 Kanana GGUF(md5 56e0a2e3…)를 깐다.
  - 이미지 인코더 파일은 월패드에 남겨 둔다.
- 12-29 16:22 현재 월패드는 12-24 데모 앱 상태다(되돌림).

## 6. 12-29 최종: 모델 파일 하나
- 원본 Kanana-2-o 체크포인트에서 텍스트 LLM과 이미지 인코더를 바로 변환해 GGUF 파일 하나로 만들었다: `kanana_o_q8_0.gguf` 1.49GB (int8 Q8_0, 오디오 부분은 뺌).
- 블록 분할 없음. LLM 실행기(llama.cpp) 하나가 이 파일 하나로 텍스트·사진을 모두 계산한다. onnxruntime 필요 없음.
- 따로 만든 두 파일과 가중치가 바이트까지 같고, PC에서 답 토큰도 같다.
- llama.cpp 기본 기능만으로는 안 된다: 텍스트 쪽은 YaRN·sliding 패치와 "파일에 비전 텐서가 같이 있어도 로드" 패치, 비전 쪽은 ggml 계산 코드를 직접 짬(`vis_gguf.h`).
- 월패드 설치: `cd ~/llmdemo/vlm && A=~/Library/Android/sdk/platform-tools/adb bash wallpad_install_vlm_app.sh` (v5)
