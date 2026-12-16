import sys
sys.path.insert(0, '/home/nsbb/.claude/skills/hdc-ppt/scripts')
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from generate_chart import COLORS, _setup

for f in ["/mnt/c/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgunbd.ttf"]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
C = COLORS
FS = (11, 5.4)


def labels(ax, bars, fmt="{:.0f}", dy=1):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + dy, fmt.format(v), ha="center", va="bottom", fontsize=9, color="#424242")


# 1. pipeline diagram
fig, ax = plt.subplots(figsize=FS, dpi=150); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis("off")
def box(x, y, w, h, t, fc, tc="white", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=tc, fontsize=fs, weight="bold" if bold else "normal", linespacing=1.35)
def arrow(x1, y1, x2, y2, c="#616161"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
ax.text(0, 52, "PC (변환, 1회)", fontsize=12, weight="bold", color=C["ink"])
box(0, 36, 19, 12, "HF 모델\nHCX SEED 0.5B\n+ 월패드 SFT", C["gray"], fs=10)
box(25, 36, 21, 12, "층별 정적 ONNX 48개\n24층 × (ATT, MLP)\n4토큰 고정 shape", C["blue"], fs=10)
box(52, 36, 21, 12, "Acuity 양자화\ncalib 168창 (르엘 제외)\nATT uint8 · MLP int16", C["orange"], fs=10)
box(79, 36, 21, 12, "NB 48개 · 0.59GB\n+ host.bin (임베딩,\nnorm, lm_head fp32)", C["green"], fs=10)
for a, b in [(19.8, 25), (46.8, 52), (73.8, 79)]:
    arrow(a, 42, b, 42)
ax.text(0, 30, "T527 보드 (자체 C 실행기, 토큰마다)", fontsize=12, weight="bold", color=C["ink"])
box(0, 6, 30, 20, "CPU (Cortex-A55, fp32)\n임베딩 · RMSNorm\nresidual 덧셈 · RoPE\nlm_head (int8 후보 → fp16 재계산)\nargmax · 추측 초안", "#ECEFF1", tc=C["ink"], fs=10)
box(40, 6, 28, 20, "NPU (VIP9000, 2 TOPS)\n층마다 ATT NB → MLP NB\n× 24층\nKV 캐시는 NB 입력 버퍼에", "#FFF3E0", tc=C["ink"], fs=10)
box(78, 6, 22, 20, "4토큰 한 번에 통과\n1행 = 실제 토큰\n3행 = 추측 초안\n맞은 만큼 한 번에 채택", "#E8F5E9", tc=C["ink"], fs=10)
arrow(30.8, 19, 40, 19); arrow(40, 12, 30.8, 12)
ax.text(35.4, 20.5, "hidden", ha="center", fontsize=8, color="#616161"); ax.text(35.4, 9.5, "출력", ha="center", fontsize=8, color="#616161")
arrow(68.8, 16, 78, 16)
ax.text(50, 0.5, "통과당 약 0.25초 (NPU 242ms) · 르엘 문장당 2.98초 · 생성 8.0 TPS", ha="center", fontsize=10, color=C["green"], weight="bold")
fig.tight_layout(); fig.savefig("c1_pipeline.png"); plt.close(fig)

# 2. mixed precision
fig, (a1, a2) = plt.subplots(1, 2, figsize=FS, dpi=150, gridspec_kw=dict(width_ratios=[1, 1.25]))
cats = ["ATT\nuint8", "ATT\nint16", "MLP\nuint8", "MLP\nint16"]; v = [3.11, 16.6, 2.79, 9.73]
b = a1.bar(cats, v, color=[C["green"], C["red"], C["green"], C["orange"]], width=0.6); _setup(a1, "HCX 한 층 NPU 시간 (ms, 보드 실측)", "ms"); labels(a1, b, "{:.1f}", 0.2)
cats = ["전부 uint8", "uint8 범위 넓힘\n(체인 지표)", "uint8 +\nint16 폴백", "MLP만 int16\n(채택)", "ATT까지 int16"]
v = [86.9, 63.0, 86.3, 92.5, 0]
b = a2.bar(cats, v, color=[C["gray"], C["red"], C["gray"], C["green"], C["red"]], width=0.6)
_setup(a2, "Kanana 1.3B 보드 TF 일치율 (%)", "%"); a2.set_ylim(0, 105); labels(a2, b[:4], "{:.1f}", 1)
a2.text(4, 4, "1.82GB\n로드 실패", ha="center", fontsize=9, color=C["red"])
a2.tick_params(axis="x", labelsize=9)
fig.tight_layout(); fig.savefig("c2_precision.png"); plt.close(fig)

# 3. speed
names = ["Kanana uint8\n(프롬프트 없음)", "Kanana\nMLP int16", "Kanana uint8\n+ 시스템 프롬프트", "Kanana int16\n+ 4토큰·추측", "HCX 0.5B SFT\n+ 4토큰·추측"]
v = [39.3, 22.7, 11.8, 9.7, 2.98]
fig, ax = plt.subplots(figsize=FS, dpi=150)
b = ax.bar(names, v, color=[C["gray"], C["gray"], C["gray"], C["orange"], C["green"]], width=0.6)
_setup(ax, "르엘 220문장 문장당 시간 (초, 보드 실측)", "초 / 문장"); labels(ax, b, "{:.1f}", 0.5)
for i, s in enumerate(["같은 답 0/220", "90/220", "45/220", "82/220", "194/220"]):
    ax.text(i, -6.5, s, ha="center", fontsize=9, color="#616161")
ax.set_ylim(0, 44); fig.subplots_adjust(bottom=0.2)
fig.tight_layout(); fig.savefig("c3_speed.png"); plt.close(fig)

# 4. model selection (FP32 rule scores)
cats = ["Kanana-2-o\n1.3B", "kanana-2\n1.3B instruct", "HCX 0.5B\n원본", "Tri-0.5B\n(Base)", "Polyglot-Ko\n1.3B (Base)", "HCX 0.5B\n+ SFT v4"]
fig, ax = plt.subplots(figsize=FS, dpi=150); x = np.arange(len(cats)); w = 0.26
ser = [("정보 질문 지어내지 않음", [99, 75, 13, 21, 58, 93], C["blue"]), ("제어 명령 처리", [80, 48, 38, 2, 8, 90], C["green"]), ("상태 질문 확인불가", [78, 35, 4, 0, 52, 96], C["orange"])]
for i, (n, vv, c) in enumerate(ser):
    labels(ax, ax.bar(x + (i - 1) * w, vv, w, label=n, color=c), dy=1)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); _setup(ax, "후보 모델 PC FP32 규칙 점수 (르엘 220, %)", "%"); ax.set_ylim(0, 110); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
fig.tight_layout(); fig.savefig("c4_models.png"); plt.close(fig)

# 5. board fidelity
cats = ["HCX SFT v4", "HCX SFT v6b\n(상식 보존)", "Qwen2.5 SFT v4", "Kanana int16\n4토큰·추측", "Qwen2.5 원본"]
tf = [99.3, 97.6, 97.3, 91.2, 86.5]; ex = [88.2, 74.5, 60.9, 37.3, 0]
fig, ax = plt.subplots(figsize=FS, dpi=150); x = np.arange(len(cats)); w = 0.36
labels(ax, ax.bar(x - w / 2, tf, w, label="TF 다음 토큰 일치 (정답 넣어 줌)", color=C["gray"]), "{:.1f}")
labels(ax, ax.bar(x + w / 2, ex, w, label="자유 생성 답이 PC FP32와 완전히 같음", color=C["green"]), "{:.1f}")
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); _setup(ax, "보드 vs PC FP32 일치 (르엘 220, %)", "%"); ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout(); fig.savefig("c5_fidelity.png"); plt.close(fig)

# 6. generalization
cats = ["HCX 0.5B\n원본", "HCX SFT v4\n(월패드만)", "HCX SFT v6d\n(+ 상식 리플레이)", "Qwen2.5\nSFT v4", "Kanana-2-o\n+ 시스템 프롬프트", "Kanana-2-o\n원본"]
gk = [87, 28, 76, 14, 45, 97]; ho = [9, 85, 84, 76, 78, None]
fig, ax = plt.subplots(figsize=FS, dpi=150); x = np.arange(len(cats)); w = 0.36
labels(ax, ax.bar(x - w / 2, gk, w, label="일반상식 87문항 정답률", color=C["blue"]))
hb = ax.bar(x[:5] + w / 2, ho[:5], w, label="월패드 새 시험셋 156문장 (held-out)", color=C["green"]); labels(ax, hb)
ax.text(x[5] + w / 2, 3, "미측정", ha="center", fontsize=8, color="#757575")
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); _setup(ax, "월패드 vs 일반상식 (PC, v4·v6d는 시드 2개 평균, %)", "%"); ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig("c6_general.png"); plt.close(fig)
print("ok")
