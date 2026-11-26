"""
SpotLess - 13주차 실험 그림

1) outputs/figures/regad_bank_k2.png
   정상 2장(K=2)에서 RegAD 판정 방식 비교: 위치별 가우시안(원래) vs 메모리 뱅크(증강 없음 / 증강+coreset) vs
   메타학습 없는 메모리 뱅크, 기준으로 경량 PatchCore(MobileNetV3). 막대 = Pixel AUROC, 막대 끝 숫자 = 메모리 크기
2) outputs/figures/metal_nut_fewshot.png
   물체형 카테고리 metal_nut에서 PatchCore few-shot (WRN-50 vs MobileNetV3), K별 Image AUROC·Pixel AUROC·AUPRO

입력: outputs/metrics/metalearning_fewshot_<카테고리>_k<K>.json (src/metalearning/fewshot_eval.py)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/week13_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
REGAD_GAUSS_MB = 2406  # benchmark_regad_wood.json의 gaussian_stats_MB (위치별 가우시안 통계만, 네트워크 28 MB 제외)


def load(cat: str, k: int) -> dict:
    return json.loads((METRICS / f"metalearning_fewshot_{cat}_k{k}.json").read_text())["methods"]


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def regad_bank() -> Path:
    rows = [("regad_meta", "RegAD 원래 (위치별 가우시안)", "#2a78d6"),
            ("regad_meta_bank_aug", "RegAD 특징 + 증강 + coreset", "#5598e7"),
            ("regad_meta_bank", "RegAD 특징 + 메모리 뱅크", "#86b6ef"),
            ("regad_nometa_bank", "메타학습 없는 특징 + 메모리 뱅크", "#b8b7b0"),
            ("patchcore_mnv3_kshot", "경량 PatchCore (MobileNetV3)", "#1baf7a")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE, sharey=True)
    for ax, cat in zip(axes, ["tile", "wood"]):
        style(ax)
        m = load(cat, 2)
        ys = list(range(len(rows)))[::-1]
        for y, (key, label, color) in zip(ys, rows):
            v, e = m[key]["mean"]["pixel_AUROC"], m[key]["std"]["pixel_AUROC"]
            mb = REGAD_GAUSS_MB if key == "regad_meta" else m[key]["mean"].get("memory_bank_MB")
            ax.barh(y, v - 0.70, left=0.70, height=0.6, color=color, xerr=e, ecolor=INK_MUTED, capsize=3, zorder=3)
            size = f"{mb:,.0f} MB" if mb >= 100 else f"{mb:.1f} MB"
            ax.text(v + 0.006, y, f"{v:.3f} · {size}", va="center", fontsize=9, color=INK)
        ax.set_yticks(ys, [r[1] for r in rows], fontsize=9.5, color=INK)
        ax.set_xlim(0.70, 1.02)
        ax.set_xlabel("Pixel AUROC (결함 위치, 시드 3개 평균 ± 표준편차)", fontsize=9.5, color=INK_MUTED)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.set_title(f"{cat} · 정상 2장", loc="left", fontsize=11.5, color=INK)
    fig.suptitle("RegAD 판정 방식 비교: 2.4 GB 가우시안 통계를 메모리 뱅크로 바꾸면 (막대 옆 = 정확도 · 판정에 필요한 정상 통계 크기)",
                 fontsize=11.5, color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.01, "가로축은 0.70부터. 경량 PatchCore 크기는 메모리 뱅크만(백본 별도). RegAD 메모리 뱅크는 K=2 메타학습 모델 공용, 증강+coreset은 등록에 약 4분.",
             fontsize=8.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    out = FIG_DIR / "regad_bank_k2.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def metal_nut() -> Path:
    shots = [2, 4, 8]
    series = [("patchcore_kshot", "PatchCore WRN-50", "#2a78d6", "o"),
              ("patchcore_mnv3_kshot", "PatchCore MobileNetV3", "#1baf7a", "D")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE, sharey=True)
    for ax, (metric, title) in zip(axes, [("image_AUROC", "Image AUROC (결함 판별)"), ("pixel_AUROC", "Pixel AUROC (결함 위치)"),
                                          ("pixel_AUPRO", "AUPRO (결함 영역 단위)")]):
        style(ax)
        for key, label, color, marker in series:
            ms = [load("metal_nut", k)[key] for k in shots]
            ax.errorbar(shots, [m["mean"][metric] for m in ms], yerr=[m["std"][metric] for m in ms], color=color,
                        marker=marker, markersize=7, linewidth=2, capsize=4, markeredgecolor=SURFACE, label=label, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(shots, [f"K={k}" for k in shots])
        ax.set_ylim(0.80, 1.0)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("정상 사진 수", fontsize=9.5, color=INK_MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("물체형 카테고리 metal_nut: 정상 K장 few-shot PatchCore (시드 3개 평균 ± 표준편차, 재학습 없음)",
                 fontsize=11.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = FIG_DIR / "metal_nut_fewshot.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(f"[saved] {regad_bank()}")
    print(f"[saved] {metal_nut()}")
