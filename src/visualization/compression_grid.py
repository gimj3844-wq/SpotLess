"""
SpotLess - 경량화 1단계(백본 3종 × coreset 3종) 결과 격자 히트맵 (10주차, 팀 회의 모델 확정용)

outputs/metrics의 결과 JSON만 모아 그리므로 재학습이 필요 없다.
  - compression_patchcore_<백본>_cs<비율>_wood.json  (src/compression/backbone_coreset.py)
  - FastFlow 기준선: fastflow_wood.json + benchmark_fastflow_wood.json

그림: 지표 4개(Image AUROC · Pixel AUROC · CPU 1스레드 속도 · 모델 크기)를 각각 3×3 격자로 그린다.
      행 = 백본, 열 = coreset 비율(10 → 5 → 1%, 오른쪽으로 갈수록 가벼움).
      네 칸 모두 "진할수록 좋음"으로 색 방향을 맞췄다 (속도·크기는 작을수록 진함).
      AUROC 두 칸은 같은 고정 범위(0.90~1.00)를 써서, 범위를 데이터에 맞춰 늘려 작은 차이를 과장하지 않는다.

결과: outputs/figures/compression_grid_wood.png

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/compression_grid.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

BACKBONES = [("wide_resnet50_2", "WRN-50"), ("resnet18", "ResNet-18"), ("mobilenetv3_large_100", "MobileNetV3")]
RATIOS = [0.1, 0.05, 0.01]
# 순차 색: 파랑 한 가지 색의 밝기 단계 (밝음 → 진함). 가장 밝은 칸도 배경과 구분되도록 250 단계부터 시작
BLUES = mcolors.LinearSegmentedColormap.from_list(
    "blues", ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])
INK, INK_MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"

# (키, 제목, 숫자 형식, 높을수록 좋은가, 색 범위 고정값 또는 None=데이터 범위, 로그 스케일)
PANELS = [
    ("image_AUROC", "Image AUROC ↑  (결함 판별)", "{:.3f}", True, (0.90, 1.00), False),
    ("pixel_AUROC", "Pixel AUROC ↑  (결함 위치)", "{:.3f}", True, (0.90, 1.00), False),
    ("cpu1_ms", "CPU 1스레드 추론 시간 ↓  (ms, 저사양 근사)", "{:.0f}", False, None, True),
    ("size_MB", "모델 크기 ↓  (MB, 메모리 뱅크 포함)", "{:.0f}", False, None, True),
]


def load(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def grid_values() -> dict[str, np.ndarray]:
    out = {key: np.full((len(BACKBONES), len(RATIOS)), np.nan) for key, *_ in PANELS}
    for i, (bb, _) in enumerate(BACKBONES):
        for j, ratio in enumerate(RATIOS):
            r = load(f"compression_patchcore_{bb}_cs{ratio}_wood.json")
            out["image_AUROC"][i, j] = r["metrics"]["image_AUROC"]
            out["pixel_AUROC"][i, j] = r["metrics"]["pixel_AUROC"]
            out["cpu1_ms"][i, j] = r["latency_ms"]["cpu_1thread"]
            out["size_MB"][i, j] = r["size"]["state_dict_MB"]
    return out


def fastflow() -> dict[str, float]:
    acc, bench = load("fastflow_wood.json")["metrics"], load("benchmark_fastflow_wood.json")
    return {"image_AUROC": acc["image_AUROC"], "pixel_AUROC": acc["pixel_AUROC"],
            "cpu1_ms": bench["latency_ms"]["cpu_1thread"], "size_MB": bench["size"]["state_dict_MB"]}


def text_color(rgba) -> str:
    r, g, b = rgba[:3]
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "#ffffff"


def plot(values: dict[str, np.ndarray], ff: dict[str, float]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), facecolor=SURFACE)
    for ax, (key, title, fmt, higher_better, fixed, log) in zip(axes.flat, PANELS):
        v = values[key]
        lo, hi = fixed if fixed else (np.nanmin(v), np.nanmax(v))
        norm = (mcolors.LogNorm if log else mcolors.Normalize)(vmin=lo, vmax=hi)
        cmap = BLUES if higher_better else BLUES.reversed()
        ax.imshow(v, cmap=cmap, norm=norm, aspect="auto")
        # 칸 사이 배경색 틈 (2px 간격 역할)
        ax.set_xticks(np.arange(0.5, len(RATIOS) - 1), minor=True)
        ax.set_yticks(np.arange(0.5, len(BACKBONES) - 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=4)
        ax.tick_params(which="minor", length=0)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=12.5,
                        color=text_color(cmap(norm(v[i, j]))))
        ax.set_xticks(range(len(RATIOS)), [f"coreset {r:.0%}" for r in RATIOS], fontsize=10, color=INK_MUTED)
        ax.set_yticks(range(len(BACKBONES)), [name for _, name in BACKBONES], fontsize=10.5, color=INK)
        ax.tick_params(which="major", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=8)
        scale = f"색 범위 {lo:.2f}~{hi:.2f} 고정" if fixed else "색 범위 = 9개 조합 최소~최대 (로그)"
        ax.text(0, -0.13, f"참고 FastFlow: {fmt.format(ff[key])}   ·   {scale}", transform=ax.transAxes,
                fontsize=9, color=INK_MUTED, va="top")
    fig.suptitle("wood · PatchCore 경량화 9개 조합 (행: 백본, 열: coreset 비율 — 오른쪽일수록 가벼움)   진할수록 좋음",
                 fontsize=13, color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.015, "속도: 전처리 제외 256×256 1장 중앙값 (MacBook Air CPU 1스레드). 크기: state_dict 기준. "
             "AUROC는 wood 테스트셋 1회 실행값이라 0.01 안팎 차이는 실질적 차이로 보기 어려움.",
             fontsize=8.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=3.2, w_pad=2.5)
    out = FIG_DIR / "compression_grid_wood.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[saved] {plot(grid_values(), fastflow())}")


if __name__ == "__main__":
    main()
