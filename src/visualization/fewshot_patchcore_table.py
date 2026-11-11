"""
SpotLess - PatchCore few-shot 백본 비교표 (11주차, 대시보드 탑재 모델 결정용)

WRN-50 PatchCore와 경량화 MobileNetV3 PatchCore를 같은 support K장(시드 0·1·2)으로 적응시킨 결과를 모은다.
둘 다 재학습 없이 K장으로 메모리 뱅크만 다시 만든다 (K장뿐이라 coreset 축소 없이 전부 사용).
  - 입력: outputs/metrics/metalearning_fewshot_<카테고리>_k<K>.json 의 patchcore_kshot, patchcore_mnv3_kshot, regad_meta
    (K=4·8의 RegAD는 K=2 모델 공용 값 regad_meta_k2model — K별 학습이 나아지지 않아 탑재 기준으로 쓰는 값)
  - 결과: outputs/metrics/fewshot_patchcore_backbones.csv

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/fewshot_patchcore_table.py
"""

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
METRICS = PROJECT_ROOT / "outputs" / "metrics"
METHODS = [("patchcore_kshot", "PatchCore WRN-50"), ("patchcore_mnv3_kshot", "PatchCore MobileNetV3"),
           ("regad_meta", "RegAD (K=2 메타학습 모델)")]


def rows() -> list[dict]:
    out = []
    for category in ["tile", "wood"]:
        for shot in [2, 4, 8]:
            methods = json.loads((METRICS / f"metalearning_fewshot_{category}_k{shot}.json").read_text())["methods"]
            for key, label in METHODS:
                if key == "regad_meta" and "regad_meta_k2model" in methods:
                    key = "regad_meta_k2model"
                m, s = methods[key]["mean"], methods[key]["std"]
                out.append({
                    "category": category, "K": shot, "method": label,
                    "image_AUROC": m["image_AUROC"], "image_AUROC_std": s["image_AUROC"],
                    "pixel_AUROC": m["pixel_AUROC"], "pixel_AUROC_std": s["pixel_AUROC"],
                    "memory_bank_MB": m.get("memory_bank_MB", ""),
                    "adapt_and_test_seconds": m["adapt_and_test_seconds"],
                })
    return out


def main() -> None:
    data = rows()
    path = METRICS / "fewshot_patchcore_backbones.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    for r in data:
        print(f"{r['category']:4} K={r['K']}  {r['method']:24} Image {r['image_AUROC']:.3f}±{r['image_AUROC_std']:.3f}"
              f"  Pixel {r['pixel_AUROC']:.3f}±{r['pixel_AUROC_std']:.3f}  bank {r['memory_bank_MB']}")
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
