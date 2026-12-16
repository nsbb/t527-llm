# 따라 하기 가이드: 한국어 LLM을 양자화해서 T527 보드 NPU에서 돌리기

- 대상 독자: LLM·양자화·NPU를 처음 보는 사람
- 예시 모델: HyperCLOVA X SEED 0.5B + 월패드 SFT (현재 보드 최선 구성)
- 이 문서의 모든 명령은 저장소 `t527-llm/`의 실제 스크립트를 그대로 옮긴 것입니다. 경로는 이 PC 기준입니다.

---

## 0. 한 장 요약

```
[PC]  HF 모델 (0.5B, fp32)
        │  ① make_board.py  : 층별로 잘라 ONNX 48개 + calib 입력 + host.bin
        ▼
      층별 ONNX (24층 × 어텐션/MLP)
        │  ② build_all.sh   : Acuity로 import → quantize → export  (ATT uint8, MLP int16)
        ▼
      NB 48개 (0.59GB)  ← NPU가 바로 실행하는 바이너리
        │  ③ stage.py       : adb로 보드에 복사
        ▼
[보드] kanana_runner (C 실행기)
        CPU: 임베딩 · RMSNorm · 덧셈 · lm_head · argmax  (fp32)
        NPU: 층마다 어텐션 NB → MLP NB  (정수 연산)
        → 문장당 약 3초, 생성 약 8 TPS
```

---

## 1. 원리 (먼저 이해해야 할 것)

### 1.1 LLM은 무엇을 계산하나
- LLM은 "다음 토큰 하나"를 맞히는 계산을 반복합니다. 토큰은 글자 조각이고, 문장 하나는 보통 15~60토큰입니다.
- 한 토큰을 만들 때마다 모델의 층(HCX 0.5B는 24층)을 순서대로 통과합니다.
- 층 하나는 두 부분입니다.
  - **어텐션(ATT)**: 앞에 나온 토큰들을 참고합니다. 앞 토큰들의 정보는 **KV 캐시**에 저장해 두고 재사용합니다.
  - **MLP**: 큰 행렬 곱 두세 번입니다. 계산량과 가중치 대부분이 여기에 있습니다.
- 층과 층 사이에는 **residual 덧셈**(입력 + 층 출력)과 **RMSNorm**(크기 정규화)이 있습니다.
- 마지막에 **lm_head**가 어휘 11만 개 각각의 점수를 내고, 가장 높은 것(argmax)을 다음 토큰으로 고릅니다(greedy).

### 1.2 양자화란
- 원래 모델의 숫자는 32비트 실수(fp32)입니다. T527 NPU는 **8비트 정수 계산이 기본 속도**입니다. int16도 되지만 3~5배 느리고, 실수 계산은 사실상 안 됩니다(실측 7초/토큰).
- 양자화는 실수를 정수로 바꾸는 것입니다. 텐서마다 **scale(눈금 간격)**과 **zero point(0의 위치)**를 정해 둡니다.

**uint8 예시 (asymmetric affine)**
- 어떤 텐서 값이 −2.0 ~ +6.0 사이라면, 이 범위를 0~255의 256칸에 나눠 담습니다.
- scale = (6.0 − (−2.0)) / 255 ≈ 0.0314, zero point = round(2.0 / 0.0314) = 64
- 실수 1.0 → 정수 round(1.0 / 0.0314) + 64 = 96
- 정수 96 → 실수 (96 − 64) × 0.0314 ≈ 1.004 (오차 0.004)
- **범위를 넓게 잡을수록 한 칸이 커져서 평범한 값들이 뭉개집니다.** 좁게 잡으면 범위 밖 값이 잘립니다.

**int16 예시 (dynamic fixed point)**
- 정수 16비트(−32768~32767)에 "소수점 위치(fl)"를 정합니다. fl=10이면 값 = 정수 / 2^10.
- 칸이 65,536개라 uint8보다 256배 촘촘하지만, NPU에서 느립니다.

### 1.3 calib(보정 데이터)은 왜 필요한가
- scale을 정하려면 "이 텐서에 실제로 어떤 값이 들어오는지"를 알아야 합니다.
- 그래서 대표 입력(calib)을 모델에 여러 번 넣어 보고 텐서마다 값의 분포를 모읍니다.
- 이 분포에서 범위를 정하는 방법이 **KL divergence** 알고리즘입니다. 원래 분포와 양자화한 분포의 차이(KL)가 가장 작아지는 잘림 지점을 고릅니다. 드물게 튀는 값은 잘라내고, 자주 나오는 값을 촘촘하게 담습니다.
- **calib이 적으면 범위를 잘못 잡습니다.** Kanana에서 기본값 20개로는 MLP 범위가 ±10으로 잡혔는데, 실제 값은 ±600까지 튀었습니다.
- **calib에는 평가 문장(르엘 220)을 절대 넣지 않습니다.** 넣으면 평가 점수가 부풀려집니다.

### 1.4 LLM 양자화가 어려운 이유와 우리가 한 대응
1. **모델 전체를 NB 하나로 만들면 실패합니다.**
   - 층마다 생긴 작은 양자화 오차가 24~32층을 지나며 쌓입니다. 토큰을 여러 개 생성하면 문맥을 잃습니다(7~8월 실험, 7가지 보정 시도 모두 실패).
   - **대응: 층마다 ATT NB, MLP NB를 따로 만들고, 층 사이 계산(덧셈, RMSNorm)과 lm_head는 CPU에서 fp32로 합니다.** 오차가 층마다 끊기고, 범위가 넓은 값(residual stream ±47)은 정수로 바꾸지 않습니다.
2. **massive activation**: 특정 토큰(공백, 마침표, 숫자 등)에서 MLP 출력이 수백까지 튑니다.
   - uint8로 이 범위를 덮으면 평범한 값이 뭉개지고, 안 덮으면 튀는 값이 잘립니다.
   - **대응: MLP만 int16, 어텐션은 uint8.** 어텐션을 int16으로 하면 층당 3.1ms가 16.6ms로 5배 느려지고, 메모리 한계(NB 총량 약 1.8GB)도 넘깁니다.
3. **NPU 호출마다 드는 고정 비용**: 1토큰씩 NB를 부르면 호출 비용이 대부분입니다.
   - **대응: 4토큰 일괄 NB**. 입력(프롬프트)은 4개씩 한 번에 처리합니다.
   - 생성할 때는 1행에 실제 토큰을, 남는 3행에 **추측 초안**(prompt-lookup: 앞 문장이나 자주 쓰는 답에서 다음에 올 토큰 3개를 찾아 넣음)을 넣고 한 번에 검증합니다. 맞은 만큼 한꺼번에 채택합니다.

### 1.5 이번에 쓴 도구
> **양자화 자체는 전부 VeriSilicon Acuity Toolkit 6.12(`pegasus quantize`)로 했습니다.** PyTorch는 모델을 층별 ONNX로 자르고 calib 입력을 만드는 데만 썼고, 직접 양자화 코드를 짜지 않았습니다. 보드 실행은 ai-sdk의 awnn 래퍼가 아니라 그 아래 VIPLite API(`vip_lite.h`)를 C 실행기에서 직접 불렀습니다.

| 도구 | 역할 | 위치 |
|---|---|---|
| **HuggingFace transformers + PyTorch** | 원본 모델 로드, 레퍼런스 계산, ONNX 그래프 생성, SFT 학습 | Docker `qwen35-env:gpu` (`--gpus all`) |
| **VeriSilicon Acuity Toolkit 6.12** (`pegasus`) | ONNX → Acuity 모델 import, 양자화(quantize), NB 생성(export) | `/home/nsbb/travail/T527/acuity-toolkit-binary-6.12.0`, Docker `t527-npu:v1.2` |
| **VivanteIDE 5.7.2** | export 단계에서 NB 컴파일러·시뮬레이터 라이브러리 제공 | `/home/nsbb/VeriSilicon/VivanteIDE5.7.2` |
| **Android NDK 27 clang** | 보드용 C 실행기 컴파일 | `C:\Users\nsbb\AppData\Local\Android\Sdk\ndk\27.0.12077973` |
| **VIPLite** (`libVIPlite.so`, `libVIPuser.so`) | 보드에서 NB를 로드·실행하는 런타임 | 보드 `/vendor/lib64` |
| **adb** | PC ↔ 보드 파일 전송·실행 | `C:\Users\nsbb\AppData\Local\Android\Sdk\platform-tools\adb.exe` |

> 프레임워크(PyTorch, Acuity)는 로컬에 설치하지 않고 **반드시 위 Docker 이미지 안에서** 씁니다. 버전이 다르면 이전에 되던 변환이 깨집니다.

---

## 2. 준비

### 2.1 확인할 것
```bash
docker images | grep -E "qwen35-env|t527-npu"   # qwen35-env:gpu, t527-npu:v1.2 가 있어야 함
nvidia-smi                                         # GPU (SFT·레퍼런스 계산용, 없으면 느리지만 CPU로도 됨)
ls /home/nsbb/travail/T527/acuity-toolkit-binary-6.12.0/bin/pegasus
ls /home/nsbb/VeriSilicon/VivanteIDE5.7.2/cmdtools
```

### 2.2 보드 연결 (WSL)
```bash
powershell.exe -NonInteractive -Command "usbipd attach --wsl --busid 1-5"   # busid는 usbipd list로 확인
A=/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe
$A devices          # 51475789d0c64881cd3 device 가 보여야 함
```

### 2.3 공통 변수 (이후 모든 명령에서 사용)
```bash
T=/home/nsbb/travail/claude/T527/t527-llm
A=/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe
GPU="docker run --rm --gpus all -v $T/M5_kanana:/m5 -v $T/M6_candidates:/m6 -v $T/M2_qwen:/m2 qwen35-env:gpu"
```
Docker 안에서는 `M5_kanana` 폴더가 `/m5`, `M6_candidates` 폴더가 `/m6`으로 보입니다.

---

## 3. (선택) 월패드 응답으로 미세조정(SFT)

원본 모델을 그대로 올리려면 이 단계를 건너뛰고 4장에서 `--model`에 원본 경로를 주면 됩니다. 다만 원본 0.5B는 월패드 규칙(정보를 지어내지 않기 등)을 거의 못 지킵니다.

```bash
cd $T/M6_candidates/scripts
python3 sft_data.py 3000                       # NLU 학습 발화 → 르엘과 비슷한 문장 제거 → work/sft/utts.json
$GPU python3 /m6/scripts/sft_teacher.py 0 2     # 교사(Kanana-2-o + 시스템 프롬프트)가 답 생성 (2개로 나눠 실행)
$GPU python3 /m6/scripts/sft_teacher.py 1 2
python3 sft_filter.py                          # 라벨과 답 종류가 안 맞는 것 버림 → work/sft/train.json (2,277개)
python3 sft_digits.py 1200                     # 숫자 든 제어 명령 템플릿 → work/sft/train_digits.json
mv ../work/sft/train_digits.json ../work/sft/train_digits1200.json   # v4는 1,200개 판을 이 이름으로 씀
# 학습 (RTX 4070 Ti S에서 2~5분). 결과: /m6/work/hcx_sft4
docker run --rm --gpus all -v $T/M5_kanana:/m5 -v $T/M6_candidates:/m6 \
  -e SFT_EXTRA=/m6/work/sft/train_digits1200.json -e SFT_OUT=/m6/work/hcx_sft4 \
  qwen35-env:gpu python3 /m6/scripts/sft_hcx.py 3 2e-5        # 인자: epoch, learning rate
```
- 상식 보존판(v6 계열)은 `sft_mix.py`로 데이터를 만들고 `SFT_BASE`, `SFT_EXTRA`를 바꿔 같은 `sft_hcx.py`로 학습합니다(보고서 E25~E26).
- 학습 원리: 정답 답변 토큰에만 loss를 겁니다. 시스템 프롬프트 없이 학습하기 때문에 보드 입력이 약 14토큰으로 짧습니다.

---

## 4. 1단계: 층별 ONNX·calib·host.bin 만들기 (`make_board.py`)

```bash
$GPU python3 /m5/scripts/port/make_board.py --name hcx6b --model /m6/work/hcx_sft6b
# 원본 모델이면: --model /m6/work/models/HyperCLOVAX-SEED-Text-Instruct-0.5B
docker run --rm -v $T/M5_kanana:/m5 alpine chown -R 1000:1000 /m5/work     # Docker가 만든 파일 소유권 정리
```
걸리는 시간: GPU 기준 약 5~10분.

이 스크립트가 하는 일(순서대로):
1. HF 모델을 fp32로 읽고 구조(층 수 24, hidden 1024, 헤드 수 등)를 읽습니다.
2. **르엘 220 문장의 PC FP32 정답 답변**을 greedy로 만듭니다(`fp32ref.json`). 나중에 보드 결과와 비교하는 기준입니다.
3. 모든 르엘 프롬프트에 공통인 앞부분(고정 prefix)을 찾아 그 K/V를 fp32로 미리 계산합니다.
4. **calib 입력**을 만듭니다.
   - 르엘이 아닌 SFT 학습 발화 40개에 모델 자신의 답을 붙인 문장을 씁니다.
   - 이 문장들을 4토큰 창으로 6칸 간격으로 잘라 모든 위치를 덮습니다(HCX: 168창).
   - 창마다 각 층의 실제 입력(hidden, cos/sin, 과거 K/V, mask)을 `.npy`로 저장합니다.
5. **층마다 ONNX 2개**(`LxxA` 어텐션, `LxxM` MLP)를 만듭니다.
   - 모양은 4토큰 고정, 문맥 128입니다.
   - 만든 ONNX로 calib을 돌려 다음 층 입력이 HF 원본과 같은지(cos) 확인합니다. 로그의 `onnx_vs_hf_worst_cos`가 1.0이어야 정상입니다.
6. **host.bin**을 만듭니다. CPU가 쓸 값들(임베딩 fp16, RMSNorm 가중치, RoPE 표, prefix K/V)이 들어 있습니다.
7. 추측 초안용 문장 모음(`draft.bin`)과 TF 평가 입력(`tf.bin`)을 만듭니다.

결과물:
- `M5_kanana/work/hcx6b/board_pf4/`: `meta.json`, `host.bin`, `fp32ref.json`, `prompts_leel.bin`, `tf.bin`, `draft.bin`
- `M5_kanana/work/chain/onnx_hcx6bpf4/L00a ... L23m/`: `block.onnx`, `calib/`

---

## 5. 2단계: Acuity로 양자화하고 NB 만들기 (`build_all.sh`)

```bash
NAME=hcx6b bash $T/M5_kanana/scripts/port/build_all.sh
# 어텐션 일부 층을 int16으로 하려면 (Qwen2.5는 전부 int16 필요): ATT16="00 01 02 ..." NAME=... bash build_all.sh
```
- 걸리는 시간: 8개 병렬로 약 8~15분(CPU).
- 출력: 블록마다 `L05a uint8 OK 4913024` 같은 줄이 나오고, 마지막에 48줄 모두 OK여야 합니다.
- 로그: `M5_kanana/work/chain/logs/`

### 5.1 Acuity(pegasus)로 직접 하는 법 — 블록 하나 기준

`build_all.sh`는 아래 4개 명령을 48개 블록에 반복할 뿐입니다. 손으로 할 때는 이 4개만 알면 됩니다.
예시는 5층 어텐션 블록 폴더 `L05a/`입니다(`block.onnx`와 `calib/`이 `make_board.py`로 이미 만들어져 있음).

**① import — ONNX를 Acuity 모델로 읽기**
```
pegasus import onnx --model block.onnx --output-model blk.json --output-data blk.data
```
→ `blk.json`(그래프 구조), `blk.data`(가중치)

**② inputmeta — 입력 설명 파일 만들기**
```
pegasus generate inputmeta --model blk.json --input-meta-output blk_inputmeta.yml
```
→ 만들어진 `blk_inputmeta.yml`에서 세 군데를 고칩니다(LLM 입력은 이미지가 아니므로).
```yaml
  - path: calib/dataset_abs.txt      # calib 목록 파일 (한 줄 = 입력 하나 세트의 .npy 경로들)
    ...
      category: undefined            # image → undefined
      reverse_channel: false         # true → false (채널 뒤집기 금지)
```
`dataset_abs.txt` 한 줄 예(실제 파일은 절대경로로 씀, 상대경로는 실행 위치에 따라 못 찾을 수 있음): `calib/s000_h.npy calib/s000_cos.npy calib/s000_sin.npy calib/s000_past_k.npy calib/s000_past_v.npy calib/s000_mask.npy`

**③ quantize — calib을 돌려 정수 범위 정하기 (이게 양자화)**
```
# 어텐션 블록: uint8
pegasus quantize --model blk.json --model-data blk.data --with-input-meta blk_inputmeta.yml \
  --quantizer asymmetric_affine --qtype uint8 --algorithm kl_divergence \
  --iterations 168 --batch-size 1 --device CPU --rebuild-all \
  --model-quantize blk_uint8.quantize

# MLP 블록: int16
pegasus quantize --model blk.json --model-data blk.data --with-input-meta blk_inputmeta.yml \
  --quantizer dynamic_fixed_point --qtype int16 --algorithm kl_divergence \
  --iterations 168 --batch-size 1 --device CPU --rebuild-all \
  --model-quantize blk_int16.quantize
```
→ `blk_uint8.quantize`: 텐서마다 정해진 scale·zero point(또는 fl)가 적힌 텍스트 파일

**④ export — 보드용 NB 만들기**
```
pegasus export ovxlib --model blk.json --model-data blk.data \
  --dtype quantized --model-quantize blk_uint8.quantize --with-input-meta blk_inputmeta.yml \
  --optimize VIP9000NANOSI_PLUS_PID0X10000016 --pack-nbg-unify \
  --viv-sdk <VivanteIDE>/cmdtools/vsimulator --target-ide-project linux64 --batch-size 1 \
  --output-path wksp_uint8/
```
→ `wksp_uint8_nbg_unify/network_binary.nb` (보드에 올리는 파일), `nbg_meta.json` (입출력 scale·zero point)

**(선택) 양자화 결과를 PC에서 미리 보기**
```
pegasus inference --model blk.json --model-data blk.data --with-input-meta blk_inputmeta.yml \
  --dtype quantized --model-quantize blk_uint8.quantize --device CPU --iterations 1
```

> pegasus를 실행하려면 환경이 한 번 잡혀 있어야 합니다: Docker `t527-npu:v1.2` 안에서 `LD_LIBRARY_PATH`에 Acuity의 `bin/lib`를 추가하고, export 때만 VivanteIDE 환경변수(`REAL_GCC`, `VIVANTE_VIP_HOME`, `EXTRALFLAGS`)를 추가로 설정합니다. 정확한 값은 `M5_kanana/scripts/acuity.sh`와 저장소 상위 `CLAUDE.md`의 Step 3~5에 있습니다. 위 명령 자체는 환경과 상관없이 같습니다.

옵션 설명:
| 옵션 | 의미 |
|---|---|
| `--quantizer asymmetric_affine --qtype uint8` | 0~255 정수 + scale + zero point (1.2절 예시) |
| `--quantizer dynamic_fixed_point --qtype int16` | 16비트 정수 + 소수점 위치(fl) |
| `--algorithm kl_divergence` | calib 분포로 잘림 범위를 고르는 방법 (1.3절) |
| `--iterations 168` | calib 입력을 몇 개 쓸지. **기본 20은 부족** |
| `--optimize VIP9000NANOSI_PLUS_PID0X10000016` | T527 NPU 정확한 기종. 틀리면 보드에서 로드 실패 |
| `--pack-nbg-unify` | 보드에서 바로 로드하는 NB 하나로 묶음 |
| `--rebuild-all` | 이전 quantize 결과를 무시하고 처음부터 다시 계산 |
| `--dtype quantized` | 양자화된 모델로 export (float이면 FP32 NB가 되는데 NPU에서 매우 느림) |

---

## 6. 3단계: 보드 실행기 컴파일 (한 번만)

실행기 소스는 `M5_kanana/scripts/board/kanana_runner.c` 하나입니다. 이름은 Kanana지만 HCX·Qwen2.5에도 그대로 씁니다. 보드에는 이미 `/data/local/tmp/kanana_board/kanana_runner8`(평가용)과 `kanana_runner9`(앱용, 저장소 소스와 동일)가 있으므로 새 보드가 아니면 이 단계는 건너뜁니다. `board_test.sh`가 `kanana_runner8`이라는 이름을 쓰므로 아래처럼 그 이름으로 만듭니다.

```bash
B=/mnt/c/Users/nsbb/AppData/Local/Temp/kanana_build      # inc/ (vip_lite.h), lib/ (보드에서 가져온 libVIPlite.so, libVIPuser.so)
mkdir -p $B/inc $B/lib && cd $B
$A pull /vendor/lib64/libVIPlite.so lib/ ; $A pull /vendor/lib64/libVIPuser.so lib/
cp /home/nsbb/travail/claude/T527/ai-sdk/viplite-tina/lib/aarch64-none-linux-gnu/v1.13/inc/vip_lite*.h inc/   # VIPLite v1.13 헤더 (보드 드라이버 버전과 같아야 함)
cp $T/M5_kanana/scripts/board/kanana_runner.c .
CL=/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/ndk/27.0.12077973/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe
$CL --target=aarch64-linux-android29 -O3 -march=armv8.2-a+fp16+dotprod -Iinc kanana_runner.c -o kanana_runner8 -Llib -lVIPlite -lVIPuser -lm
$A shell mkdir -p /data/local/tmp/kanana_board && $A push kanana_runner8 /data/local/tmp/kanana_board/ && $A shell chmod 755 /data/local/tmp/kanana_board/kanana_runner8
```

실행기가 하는 일:
- 시작할 때 NB 48개를 모두 메모리에 올립니다(HCX 약 2초).
- 토큰마다:
  1. 임베딩(fp16)을 꺼냅니다.
  2. 층마다 RMSNorm(CPU) → **어텐션 NB(NPU)** → 덧셈(CPU) → RMSNorm(CPU) → **MLP NB(NPU)** → 덧셈(CPU)을 반복합니다.
  3. 마지막 norm 뒤 lm_head를 계산합니다. int8 내적(ARM sdot)으로 후보 8개를 고르고 fp16으로 다시 계산합니다.
  4. argmax로 다음 토큰을 고릅니다.
- KV 캐시는 어텐션 NB의 입력 버퍼에 바로 씁니다(복사 없음).
- 4토큰 경로: 한 번 통과에 4행을 넣고, 생성 중에는 추측 초안 3개를 함께 검증합니다.
- 실행 모드(환경변수):
  - `KTF=1`: TF 평가
  - `KCHAT=1`: 대화(앱이 씀)
  - `KNOSPEC=1`: 추측 검증 끔
  - `KMASKCLIP=1`: 마스크 값을 양자화 범위 안으로 맞춤 (`board_test.sh`는 모든 모델에 켬)

---

## 7. 4단계: 보드에 올리기 (`stage.py`)

```bash
cd $T/M5_kanana/scripts/port && python3 stage.py hcx6b 4
# → NB total 0.59 GB, pushed /data/local/tmp/hcx6b_pf4
```
- NB 48개와 `blocks.txt`(블록별 NB 파일·입출력 순서), `host.bin`, 평가 입력을 보드의 `/data/local/tmp/hcx6b_pf4/`에 복사합니다.
- 보드 저장공간을 먼저 확인합니다: `$A shell df -h /data`.

---

## 8. 5단계: 보드에서 실행하고 평가하기

> **NPU는 한 번에 한 프로세스만 쓸 수 있습니다.** 대화 앱이 모델을 잡고 있으면 먼저 끕니다: `$A shell am force-stop com.hdclabs.llmchat`. 안 끄면 종료 코드 139(메모리 오류)로 죽습니다.

### 8.1 한 번에 전부 (권장)
```bash
cd $T/M5_kanana/scripts/port && ./board_test.sh hcx6b /m6/work/hcx_sft6b      # 인자: 이름, 토크나이저 경로(Docker 안)
```
순서대로 실행되는 것(약 20~30분):
1. TF 220 문장: 보드 argmax가 PC FP32 다음 토큰과 같은 비율. 출력 예: `top1 3032/3108 = 0.9755`
2. 르엘 220 자유 생성(추측 검증 켬): 로그에 문장마다 시간, 토큰 수, NPU 통과 수가 나옵니다.
3. 같은 생성을 추측 검증을 끄고 한 번 더 합니다.
4. 결과를 글자로 디코딩합니다: `M5_kanana/results/leel/hcx6b_t527.json`

### 8.2 직접 한 줄씩 (이해용)
```bash
D=/data/local/tmp/hcx6b_pf4; R="KMASKCLIP=1 /data/local/tmp/kanana_board/kanana_runner8"   # board_test.sh와 같은 실행 파일·옵션
$A shell "cd /data/local/tmp/kanana_board && KTF=1 $R $D $D/tf.bin $D/tf_out.txt"          # TF 평가
$A shell "cd /data/local/tmp/kanana_board && $R $D $D/prompts_leel.bin $D/out_leel.txt 0 64"  # 르엘 생성, 최대 64토큰
$A pull $D/out_leel.txt .                                                                      # 결과 토큰 id
```

### 8.3 채점과 비교
```bash
cd $T/M6_candidates && python3 scripts/compare.py            # 르엘 규칙 점수 (정보 지어내지 않음 / 제어 처리 / 상태 확인불가)
python3 scripts/heldout_score.py                              # 새 시험셋 156 (PC)
python3 scripts/gk_score.py "v6b=results/gk/hcx_sft6b.json"   # 일반상식 97 (PC)
```

### 8.4 앱으로 직접 대화
- 보드 폴더에 `chat.json`(대화 템플릿)과 `tok.txt`(토크나이저)를 넣으면 대화 앱 목록에 나타납니다. HCX 계열은 `hcx_pf4`의 두 파일을 그대로 복사하면 됩니다(같은 토크나이저인지 md5로 확인).
- 자세한 내용은 `M7_chat_app/README.md`에 있습니다.

---

## 9. 결과를 읽는 법

| 지표 | 뜻 | HCX v4 보드 값 |
|---|---|---|
| TF | 정답 토큰을 넣어 주면서 다음 토큰이 PC와 같은 비율. 오차가 쌓이지 않아 후하게 나옴 | 99.3% |
| 같은 답 | 보드가 끝까지 스스로 만든 답이 PC FP32 답과 토큰까지 같은 문장 수. 실제 품질에 가까움 | 194/220 |
| 문장당 시간 | 입력 처리 + 생성 전체 (보드 벽시계) | 2.98초 |
| TPS | 초당 생성 토큰 | 생성 8.0 |
| TTFT | 첫 토큰까지 걸린 시간 (앱) | 0.8~1.4초 |

---

## 10. 자주 나는 오류

| 증상 | 원인 | 해결 |
|---|---|---|
| import에서 `IndexError: list index out of range` | Acuity 라이브러리 경로 미설정 | `LD_LIBRARY_PATH`에 `/acuity612/bin/lib` 추가 (위 `LIBS`) |
| export에서 `Fatal model compilation error: 512` | VivanteIDE 환경변수 누락 | `REAL_GCC`, `VIVANTE_VIP_HOME`, `EXTRALFLAGS` 모두 설정 |
| 보드에서 `create network failed` | optimize 기종 틀림 | `VIP9000NANOSI_PLUS_PID0X10000016` |
| 보드에서 NB 로드 중 멈춤 | NB 총량이 약 1.8GB 초과 | int16 층 수 줄이기 |
| 실행기 종료 코드 139 | 다른 프로세스가 NPU 사용 중 (앱 등) | 앱 force-stop 후 재실행 |
| `make_board.py` 로그 `onnx_vs_hf_worst_cos`가 1.0이 아님 | ONNX 그래프가 HF와 다름 | 모델 구조(q/k norm, bias, RoPE)를 확인. 양자화 전에 반드시 맞출 것 |
| TF가 크게 낮음 (예: 60%대) | calib 부족 또는 어텐션 uint8이 안 맞는 모델 | `--iterations`(ITER) 확인, `ATT16`으로 어텐션 int16 |
| bf16·fp32 NB | NPU가 지원 안 함 (export 실패 또는 7초/토큰) | 쓰지 않음 |

---

## 11. 파일 지도

| 경로 | 내용 |
|---|---|
| `M5_kanana/scripts/port/make_board.py` | 1단계: 층별 ONNX·calib·host.bin |
| `M5_kanana/scripts/port/build_all.sh` → `scripts/build_block.sh` → `scripts/acuity.sh` | 2단계: Acuity 양자화·NB |
| `M5_kanana/scripts/board/kanana_runner.c` | 보드 C 실행기 |
| `M5_kanana/scripts/port/stage.py`, `board_test.sh` | 보드 복사, 보드 평가 일괄 |
| `M5_kanana/scripts/make_prefill_onnx.py`, `make_split_onnx.py`, `make_block_onnx.py` | ONNX 그래프를 직접 만드는 코드 (어텐션·MLP 4토큰 버전) |
| `M6_candidates/scripts/sft_*.py` | SFT 데이터·학습 |
| `M6_candidates/scripts/compare.py`, `heldout_score.py`, `gk_score.py` | 채점 |
| `M7_chat_app/` | 보드 대화 앱 |
| `EXPERIMENT_REPORT.md` | 왜 이렇게 했는지 (실험 E1~E26, 부록 D 질문과 답) |
