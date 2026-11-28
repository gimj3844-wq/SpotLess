"""
SpotLess - 경량화 단계 그래프 (wood, PatchCore)

시작 모델(WRN-50, coreset 10%)에서 백본 교체 → coreset 축소 → ONNX 변환으로 한 단계씩 바꿀 때
크기·CPU 1스레드 추론 시간·정확도가 어떻게 바뀌는지 한 그림으로 보여 준다. INT8(백본만)은 선택 단계로 따로 표시.

입력: outputs/metrics/tradeoff_summary_wood.csv (백본 × coreset, src/visualization/tradeoff_figure.py)
      outputs/metrics/quantization_summary_wood.csv (ONNX·INT8, src/compression/quantize.py)
출력: outputs/figures/compression_stages_wood.png (보고서·PPT용)
      outputs/metrics/compression_stages_wood.csv (대시보드에서 직접 차트로 그릴 수 있는 표)

주의: 단계 0~2의 CPU 시간은 tradeoff(benchmark) 측정, 단계 3~4는 양자화 실험 측정이다. 같은 1스레드·1장 중앙값 방식이지만
측정 회차가 달라 단계 2의 PyTorch 시간은 양자화 실험에서 105.1 ms로 재측정됐다(표에는 tradeoff 값 103.3 ms).
크기는 단계 0~2 = PyTorch state_dict(메모리 뱅크 포함), 단계 3~4 = ONNX 파일 + 메모리 뱅크.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/compression_stages_figure.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

INK, INK_MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e5e0", "#ffffff"
BAR, BAR_FINAL = "#84b9f3", "#1757ac"   # 같은 파랑 계열: 중간 단계는 옅게, 최종 탑재 형식은 진하게
IMAGE_C, PIXEL_C = "#257de0", "#f47230"  # 정확도 2계열 (검증 통과, 주황은 대비 3:1 미만이라 값 라벨 표시)

# (표시 이름, 출처, 출처에서 찾는 이름/형식, 최종 여부, 선택 단계 여부)
STAGES = [
    ("시작\nWRN-50\ncoreset 10%", "tradeoff", "PatchCore WRN-50 10%", False, False),
    ("① 백본 교체\nMobileNetV3\n ", "tradeoff", "PatchCore MobileNetV3 10%", False, False),
    ("② coreset\n축소\n10% → 1%", "tradeoff", "PatchCore MobileNetV3 1%", False, False),
    ("③ ONNX\n변환 FP32\n(탑재)", "quant", "onnx_fp32", True, False),
    ("(선택)\nINT8\n백본만", "quant", "onnx_int8_backbone", False, True),
]


def read_csv(name: str) -> list[dict]:
    with open(METRICS / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def collect() -> list[dict]:
    tradeoff = {r["name"]: r for r in read_csv("tradeoff_summary_wood.csv")}
    quant = {r["format"]: r for r in read_csv("quantization_summary_wood.csv") if r["model"] == "patchcore_mnv3"}
    rows = []
    for label, source, key, final, optional in STAGES:
        r = tradeoff[key] if source == "tradeoff" else quant[key]
        rows.append({"stage": " ".join(label.split()), "label": label, "final": final, "optional": optional,
                     "size_MB": float(r["size_MB"]),
                     "cpu1_ms": float(r["cpu1_ms"] if source == "tradeoff" else r["cpu_1thread_ms"]),
                     "image_AUROC": float(r["image_AUROC"]), "pixel_AUROC": float(r["pixel_AUROC"]),
                     "source": "tradeoff_summary_wood.csv" if source == "tradeoff" else "quantization_summary_wood.csv"})
    return rows


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=8.5, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)


def bars(ax, rows, key, unit, title, fmt) -> None:
    style(ax)
    xs = range(len(rows))
    for x, r in zip(xs, rows):
        color = BAR_FINAL if r["final"] else BAR
        ax.bar(x, r[key], width=0.62, color=SURFACE if r["optional"] else color, edgecolor=color,
               hatch="////" if r["optional"] else None, linewidth=1.2 if r["optional"] else 0, zorder=3)
        ax.text(x, r[key], fmt.format(r[key]) + unit, ha="center", va="bottom", fontsize=9,
                color=INK, fontweight="bold" if r["final"] else "normal")
    first, final = rows[0][key], next(r[key] for r in rows if r["final"])
    ax.set_title(f"{title}   {first:,.0f} → {final:,.0f}{unit} (약 {first / final:.1f}분의 1)" if key == "size_MB"
                 else f"{title}   {first:,.0f} → {final:,.1f}{unit} (약 {first / final:.1f}배 빠름)",
                 loc="left", fontsize=11, color=INK)
    ax.set_xticks(list(xs), [r["label"] for r in rows], fontsize=8.5, color=INK)
    ax.set_ylim(0, max(r[key] for r in rows) * 1.15)


def accuracy(ax, rows) -> None:
    style(ax)
    xs = list(range(len(rows)))
    for key, label, color, marker, dy in [("image_AUROC", "Image AUROC (결함 판별)", IMAGE_C, "o", 0.006),
                                          ("pixel_AUROC", "Pixel AUROC (결함 위치)", PIXEL_C, "s", -0.012)]:
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2, label=label, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + dy, f"{y:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0.90, 1.0)
    ax.set_xticks(xs, [r["label"] for r in rows], fontsize=8.5, color=INK)
    ax.set_title("정확도   떨어지지 않음 (위치 정확도는 오히려 0.932 → 0.949)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower left")


def main() -> None:
    rows = collect()
    with open(METRICS / "compression_stages_wood.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "size_MB", "cpu1_ms", "image_AUROC", "pixel_AUROC", "final", "optional", "source"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in rows)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    bars(axes[0], rows, "size_MB", " MB", "모델 크기", "{:,.0f}")
    bars(axes[1], rows, "cpu1_ms", " ms", "CPU 1스레드 추론", "{:,.1f}")
    accuracy(axes[2], rows)
    fig.suptitle("경량화 단계별 변화 (wood, PatchCore): 백본 교체 → coreset 축소 → ONNX 변환",
                 fontsize=13, color=INK, x=0.012, ha="left")
    fig.text(0.012, 0.01, "진한 막대 = 대시보드 탑재 형식(ONNX FP32), 빗금 = 선택 단계(INT8, 이 CPU에서는 속도 이득이 작음). "
             "CPU 시간 = Apple Silicon 1스레드 1장 중앙값(전처리 제외). 크기 = 모델 + 메모리 뱅크.",
             fontsize=8.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out = FIG_DIR / "compression_stages_wood.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"[saved] {out}")
    print(f"[saved] {METRICS / 'compression_stages_wood.csv'}")


if __name__ == "__main__":
    main()
