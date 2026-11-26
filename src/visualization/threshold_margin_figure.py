"""
SpotLess - 새 제품 판정 기준(여유 계수) 검증 그림 (12주차)

입력: outputs/metrics/deploy_threshold_margin.json (src/deploy/verify_threshold.py)
그림: outputs/figures/deploy_threshold_margin.png
      왼쪽 = 정상을 결함으로 판정한 비율(FPR), 오른쪽 = 결함을 놓친 비율(FNR). 가로축 = 여유 계수, 선 = 카테고리
      (정상 2·4·8장 × 시드 3개 = 9회 평균, 음영 = 최소~최대)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/threshold_margin_figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
COLORS = {"tile": "#2a78d6", "wood": "#eb6834"}
MARKERS = {"tile": "o", "wood": "s"}


def main() -> None:
    data = json.loads((METRICS / "deploy_threshold_margin.json").read_text())
    margins = [float(m) for m in data["runs"][0]["margins"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE, sharey=True)
    for ax, key, title in [(axes[0], "FPR", "정상을 결함으로 판정 (FPR)"), (axes[1], "FNR", "결함을 놓침 (FNR)")]:
        ax.set_facecolor(SURFACE)
        for cat in ["tile", "wood"]:
            runs = [r for r in data["runs"] if r["category"] == cat]
            vals = np.array([[r["margins"][str(m)][key] for m in margins] for r in runs])
            ax.fill_between(margins, vals.min(0), vals.max(0), color=COLORS[cat], alpha=0.12, linewidth=0)
            ax.plot(margins, vals.mean(0), color=COLORS[cat], marker=MARKERS[cat], markersize=7, linewidth=2,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{cat} (9회 평균)", zorder=3)
        ax.axvline(1.2, color=INK_MUTED, linestyle="--", linewidth=1)
        ax.text(1.205, 0.97, "기본 ×1.2", color=INK_MUTED, fontsize=9, va="top", transform=ax.get_xaxis_transform())
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        ax.set_xlabel("여유 계수 (임계값 = 정상 사진 leave-one-out 최대 점수 × 계수)", fontsize=9.5, color=INK_MUTED)
        ax.set_xticks(margins, [f"×{m:g}" for m in margins])
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK_MUTED, labelsize=9)
    axes[0].set_ylabel("비율", fontsize=10, color=INK)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("새 제품 판정 기준 검증: 정상 사진만으로 정한 임계값의 오판정률 (정상 2·4·8장 × 시드 3개, 음영 = 최소~최대)",
                 fontsize=12, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG_DIR / "deploy_threshold_margin.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
