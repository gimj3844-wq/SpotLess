"""
SpotLess - 메타러닝 few-shot 결과 검증 그림 (10주차)

결과 JSON·학습 로그만 모아 그리므로 재학습이 필요 없다. K=4·8 모델을 따로 학습하면 다시 실행만 하면 된다.
  - outputs/metrics/metalearning_fewshot_<카테고리>_k<K>.json  (src/metalearning/fewshot_eval.py)
  - results/RegAD/<카테고리>/k<K>/train_log.json            (src/metalearning/train_regad.py)

그림 1: outputs/figures/metalearning_kshot.png
        K(정상 support 장수)별 Image·Pixel AUROC, 시드 3개 평균 ± 표준편차(오차 막대), 방법 5개 × tile·wood
그림 2: outputs/figures/metalearning_train_loss.png
        RegAD 메타학습 손실 곡선 (에폭별 평균 손실)

주의: 표준편차는 "support K장을 시드별로 다르게 뽑았을 때"의 편차다. RegAD 학습은 대상별 1회뿐이라
      학습 자체의 시드 편차는 들어 있지 않다. K=2 모델 하나로 K=4·8까지 평가했던 이전 값은 JSON의 regad_meta_k2model에 보관한다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/metalearning_figures.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REGAD_DIR = PROJECT_ROOT / "results" / "RegAD"
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

CATEGORIES = ["tile", "wood"]
SHOTS = [2, 4, 8]
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
# 방법별 색은 고정 순서 (dataviz validate_palette.js 통과). 대비가 낮은 색이 있어 색만으로 구분하지 않도록 마커 모양·선 종류를 함께 쓴다
METHODS = {
    "regad_meta": ("RegAD (메타학습)", "#2a78d6", "o", "-"),
    # K별 모델과 비교용: K=2로 학습한 모델 하나로 K=2·4·8을 평가한 값 (같은 RegAD라 같은 파랑, 점선·빈 마커로 구분)
    "regad_meta_k2model": ("RegAD (메타학습, K=2 모델 공용)", "#2a78d6", "o", ":"),
    "regad_nometa": ("RegAD (메타학습 없음)", "#eb6834", "s", "--"),
    "patchcore_kshot": ("PatchCore", "#1baf7a", "D", "-"),
    "padim_kshot": ("PaDiM", "#eda100", "^", "-"),
    "winclip_kshot": ("WinCLIP", "#e87ba4", "v", "-"),
}
CATEGORY_COLOR = {"tile": "#2a78d6", "wood": "#eb6834"}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b8b7b0")
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def load_fewshot() -> dict:
    data = {}
    for c in CATEGORIES:
        for k in SHOTS:
            f = METRICS / f"metalearning_fewshot_{c}_k{k}.json"
            if f.exists():
                data[(c, k)] = json.loads(f.read_text())
    return data


def plot_kshot(data: dict) -> Path:
    rows = [("image_AUROC", "Image AUROC (결함 판별)"), ("pixel_AUROC", "Pixel AUROC (결함 위치)")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), facecolor=SURFACE, sharex=True)
    for r, (metric, ylabel) in enumerate(rows):
        values = [m[stat][metric] for d in data.values() for m in d["methods"].values() for stat in ("mean",)]
        lo, hi = min(values) - 0.03, min(1.0, max(values) + 0.015)
        for col, c in enumerate(CATEGORIES):
            ax = axes[r, col]
            style(ax)
            for key, (name, color, marker, ls) in METHODS.items():
                pts = []
                for k in SHOTS:
                    methods = data.get((c, k), {}).get("methods", {})
                    if key in methods:
                        pts.append((k, methods[key]))
                    elif key == "regad_meta_k2model" and "/k2/" in methods.get("regad_meta", {}).get("checkpoint", ""):
                        pts.append((k, methods["regad_meta"]))  # K=2에서는 두 선이 같은 모델

                if not pts:
                    continue
                xs = [k for k, _ in pts]
                ys = [m["mean"][metric] for _, m in pts]
                es = [m["std"][metric] for _, m in pts]
                hollow = key == "regad_meta_k2model"
                ax.errorbar(xs, ys, yerr=es, color=color, marker=marker, markersize=7, linestyle=ls, linewidth=2,
                            capsize=4, elinewidth=1.4, zorder=3, label=name,
                            markerfacecolor=SURFACE if hollow else color,
                            markeredgecolor=color if hollow else SURFACE, markeredgewidth=1.5)
            ax.set_ylim(lo, hi)
            ax.set_xscale("log", base=2)
            ax.set_xticks(SHOTS, [f"K={k}" for k in SHOTS])
            ax.set_xlim(1.7, 9.5)
            ax.spines["bottom"].set_bounds(SHOTS[0], SHOTS[-1])
            n_test = next(data[(c, k)]["test_images"] for k in SHOTS if (c, k) in data)
            if r == 0:
                ax.set_title(f"{c}  (대상 테스트 {n_test}장)", fontsize=12, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=10, color=INK)
            if r == 1:
                ax.set_xlabel("support로 쓴 정상 사진 수 K", fontsize=10, color=INK_MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("메타러닝 few-shot 전이: 정상 K장으로 적응했을 때의 정확도 (시드 3개 평균 ± 표준편차)",
                 fontsize=13, color=INK, x=0.02, ha="left")
    # RegAD 메타학습 모델이 K마다 따로 학습된 것인지 JSON의 checkpoint 경로로 판단해 캡션에 적는다
    ckpts = {k: d["methods"].get("regad_meta", {}).get("checkpoint", "") for (_, k), d in data.items()}
    per_k = all(f"/k{k}/" in path for k, path in ckpts.items())
    model_note = "K마다 따로 학습한 모델로 평가" if per_k else "K=2로 학습한 모델로 K=2·4·8 공통 평가"
    fig.text(0.02, 0.012, f"오차 막대 = support K장을 시드 0·1·2로 다르게 뽑았을 때의 표준편차 (RegAD 학습은 대상·K별 1회, "
             f"{model_note}). 세로축 범위는 행마다 같음.", fontsize=8.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.88), h_pad=1.5, w_pad=3)
    out = FIG_DIR / "metalearning_kshot.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def load_logs() -> list[dict]:
    logs = []
    for f in sorted(REGAD_DIR.glob("*/k*/train_log.json")):
        log = json.loads(f.read_text())
        log["shot"] = int(re.search(r"k(\d+)", f.parent.name).group(1))
        logs.append(log)
    return logs


def plot_loss(logs: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=SURFACE)
    style(ax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
    shot_style = {2: "-", 4: "--", 8: ":"}
    for log in logs:
        h = log["history"]
        name = f"{log['target']} · K={log['shot']}"
        color = CATEGORY_COLOR.get(log["target"], "#6b6a64")
        ax.plot([e["epoch"] for e in h], [e["loss"] for e in h], color=color, linewidth=2,
                linestyle=shot_style.get(log["shot"], "-"), label=f"{name}  (학습 {log['fit_seconds'] / 60:.0f}분)", zorder=3)
    epochs = max(len(log["history"]) for log in logs)
    ax.set_xlim(0.5, epochs + 0.5)
    ax.spines["bottom"].set_bounds(1, epochs)
    ax.set_xlabel("에폭", fontsize=10, color=INK_MUTED)
    ax.set_ylabel("메타학습 손실 (음수 코사인 유사도, 낮을수록 좋음)", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    shots = sorted({log["shot"] for log in logs})
    missing = [k for k in SHOTS if k not in shots]
    note = f"K={'·'.join(map(str, missing))} 모델은 아직 학습 전" if missing else "K별 모델 모두 포함"
    ax.set_title(f"RegAD 메타학습 손실 곡선 (MVTec 14개 카테고리 에피소드, MPS) — {note}",
                 fontsize=11.5, color=INK, loc="left")
    fig.tight_layout()
    out = FIG_DIR / "metalearning_train_loss.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[saved] {plot_kshot(load_fewshot())}")
    logs = load_logs()
    if logs:
        print(f"[saved] {plot_loss(logs)}")
    else:
        print(f"[skip] {REGAD_DIR}에 train_log.json이 없어 손실 곡선을 건너뜀")


if __name__ == "__main__":
    main()
