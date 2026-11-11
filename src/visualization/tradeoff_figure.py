"""
SpotLess - 중간보고용 정확도-속도-크기 트레이드오프 그림 (10주차)

outputs/metrics의 결과 JSON만 모아 그리므로 재실행·재학습이 필요 없다.
  - compression_patchcore_<백본>_cs<비율>_wood.json  (src/compression/backbone_coreset.py)
  - benchmark_<모델>_wood.json + <모델>_wood.json    (src/evaluation/benchmark_models.py, 각 모델 학습 스크립트)

결과: outputs/figures/tradeoff_wood.png (왼쪽: CPU 1스레드 속도, 오른쪽: 모델 크기 — 둘 다 세로축은 Pixel AUROC)
      outputs/metrics/tradeoff_summary_wood.csv (보고서·PPT 표 원본)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/tradeoff_figure.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

# 그룹 색은 고정 순서 (PatchCore 백본 3종 + 기타 모델)
GROUPS = {
    "PatchCore · WRN-50": "#2a78d6",
    "PatchCore · ResNet-18": "#eb6834",
    "PatchCore · MobileNetV3": "#1baf7a",
    "다른 모델": "#6b6a64",
}
BACKBONE_NAME = {"wide_resnet50_2": "WRN-50", "resnet18": "ResNet-18", "mobilenetv3_large_100": "MobileNetV3"}
# 벤치마크 이름: (표시 이름, 정확도 JSON)
OTHERS = {
    "fastflow": ("FastFlow", "fastflow_wood.json"),
    "padim": ("PaDiM", "padim_wood.json"),
    "efficientad": ("EfficientAD", "efficientad_wood_steps1000.json"),
    "reverse_distillation": ("RD", "reverse_distillation_wood.json"),
    "winclip": ("WinCLIP", "winclip_wood.json"),
    "regad": ("RegAD (K=2)", "metalearning_fewshot_wood_k2.json"),
    "resnet18_supervised": ("지도학습 ResNet-18", "resnet18_supervised_wood.json"),
    "autoencoder": ("Autoencoder", "autoencoder_wood.json"),
}


def load(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def rows() -> list[dict]:
    out = []
    for f in sorted(METRICS.glob("compression_patchcore_*_wood.json")):
        r = load(f.name)
        b = BACKBONE_NAME[r["backbone"]]
        out.append({
            "name": f"PatchCore {b} {r['coreset_sampling_ratio']:.0%}", "group": f"PatchCore · {b}",
            "image_AUROC": r["metrics"]["image_AUROC"], "pixel_AUROC": r["metrics"]["pixel_AUROC"],
            "FPR": r["error_rates"]["false_positive_rate"], "FNR": r["error_rates"]["false_negative_rate"],
            "size_MB": r["size"]["state_dict_MB"], "mps_ms": r["latency_ms"]["mps"], "cpu1_ms": r["latency_ms"]["cpu_1thread"],
        })
    for key, (label, acc_file) in OTHERS.items():
        if not (METRICS / f"benchmark_{key}_wood.json").exists() or not (METRICS / acc_file).exists():
            print(f"[skip] {label}: 결과 파일 없음 (학습·벤치마크 후 다시 실행)")
            continue
        bench, acc = load(f"benchmark_{key}_wood.json"), load(acc_file)
        m = acc["methods"]["regad_meta"]["mean"] if key == "regad" else acc["metrics"]
        lat = bench["latency_ms"]
        er = bench.get("error_rates") or {}
        out.append({
            "name": label, "group": "다른 모델",
            "image_AUROC": round(m["image_AUROC"], 4), "pixel_AUROC": round(m["pixel_AUROC"], 4),
            "FPR": er.get("false_positive_rate"), "FNR": er.get("false_negative_rate"),
            "size_MB": bench["size"]["state_dict_MB"],
            # RegAD는 적응이 끝난 뒤의 1장 추론 시간 (적응 시간은 JSON의 adapt_total)
            "mps_ms": lat["mps"]["per_image"] if key == "regad" else lat["mps"],
            "cpu1_ms": lat["cpu_1thread"]["per_image"] if key == "regad" else lat["cpu_1thread"],
        })
    return out


# 왼쪽(속도) 그림에서 점이 붙어 있는 라벨만 위치를 옮긴다 (기본: 오른쪽 위)
LEFT_OFFSET = {"RegAD (K=2)": (6, 8), "PatchCore MobileNetV3 1%": (-26, -12), "PaDiM": (6, -13),
               "PatchCore ResNet-18 1%": (-24, 2), "PatchCore ResNet-18 5%": (2, 7), "PatchCore MobileNetV3 5%": (-4, 7)}


def plot(data: list[dict]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, key, xlabel in [(axes[0], "cpu1_ms", "CPU 1스레드 추론 시간 (ms, 로그) — 저사양 근사"),
                            (axes[1], "size_MB", "모델 크기 (MB, 로그) — 메모리 뱅크·가우시안 포함")]:
        for group, color in GROUPS.items():
            pts = [d for d in data if d["group"] == group]
            ax.scatter([d[key] for d in pts], [d["pixel_AUROC"] for d in pts], s=70, color=color, label=group,
                       edgecolor="white", linewidth=2, zorder=3)
            for d in pts:
                text = d["name"].split()[-1] if group != "다른 모델" else d["name"]
                offset = LEFT_OFFSET.get(d["name"], (6, 4)) if key == "cpu1_ms" else (6, 4)
                ax.annotate(text, (d[key], d["pixel_AUROC"]), xytext=offset, textcoords="offset points",
                            fontsize=8.5, color="#3a3a36")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(True, color="#e6e5e0", linewidth=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#555", labelsize=9)
    axes[0].set_ylabel("Pixel AUROC (결함 위치 정확도)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("wood: 정확도-속도-크기 트레이드오프 (왼쪽 위 = 빠르고 정확, 오른쪽 그림 왼쪽 위 = 작고 정확)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = FIG_DIR / "tradeoff_wood.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = rows()
    with open(METRICS / "tradeoff_summary_wood.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"[saved] {plot(data)}")
    print(f"[saved] {METRICS / 'tradeoff_summary_wood.csv'}")


if __name__ == "__main__":
    main()
