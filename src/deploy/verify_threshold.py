"""
SpotLess - 새 제품 판정 기준(정상 사진 leave-one-out 임계값) 추가 검증 (12주차)

대시보드의 "새 제품 등록"과 똑같이 PatchCoreONNX.register_product로 정상 K장을 등록한 뒤, 그 제품의 테스트셋 전체를 판정한다.
  - 대상: tile, wood (wood도 "처음 보는 제품"처럼 정상 K장만으로 등록) × K = 2·4·8 × 시드 0·1·2
    support 사진은 few-shot 실험과 같다 (metalearning.data.sample_support_indices)
  - 임계값 = leave-one-out 최대 점수 × 여유 계수. 계수 후보 MARGINS를 한 번의 채점으로 모두 비교한다
  - 계수 고르는 규칙 (결과를 보기 전에 정함): tile에서 균형 정확도 = ((1−FPR) + (1−FNR)) / 2 의 평균이 가장 높은 계수,
    같으면 FPR이 낮은(큰) 계수. 고른 계수로 wood를 확인한다 → wood 결과는 계수 선택에 쓰이지 않음
  - 배포 폴더(deploy/patchcore_mnv3)는 바꾸지 않는다 (임시 복사본에서 등록)

결과: outputs/metrics/deploy_threshold_margin.json (조건별 상세), deploy_threshold_margin.csv (계수별 요약)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/deploy/verify_threshold.py
"""

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchmetrics.functional.classification import binary_auroc

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deploy.patchcore_onnx import DEPLOY_DIR, SIZE, PatchCoreONNX, load_image  # noqa: E402
from metalearning.data import sample_support_indices  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "MVTec"
CATEGORIES = ["tile", "wood"]
SHOTS = [2, 4, 8]
SEEDS = [0, 1, 2]
MARGINS = [1.0, 1.05, 1.1, 1.2, 1.3, 1.5]
SELECT_ON = "tile"


def test_set(category: str) -> list[tuple[Path, bool, Path | None]]:
    items = []
    for d in sorted((DATA_ROOT / category / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            mask = DATA_ROOT / category / "ground_truth" / d.name / f"{p.stem}_mask.png"
            items.append((p, d.name != "good", mask if d.name != "good" else None))
    return items


def load_mask(mask: Path | None) -> np.ndarray:
    if mask is None:
        return np.zeros((SIZE, SIZE), np.int64)
    return (np.asarray(Image.open(mask).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 0).astype(np.int64)


def rates(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = scores > threshold
    fpr = float((pred & ~labels).sum() / (~labels).sum())
    fnr = float((~pred & labels).sum() / labels.sum())
    return {"FPR": round(fpr, 4), "FNR": round(fnr, 4), "balanced_acc": round(((1 - fpr) + (1 - fnr)) / 2, 4)}


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="pc_margin_"))
    runs = []
    try:
        shutil.copytree(DEPLOY_DIR, tmp / "d")
        pc = PatchCoreONNX(tmp / "d")
        for category in CATEGORIES:
            tests = test_set(category)
            labels = np.array([t[1] for t in tests])
            masks = torch.from_numpy(np.stack([load_mask(t[2]) for t in tests]))
            train = sorted((DATA_ROOT / category / "train" / "good").glob("*.png"))
            for shot in SHOTS:
                for seed in SEEDS:
                    support = [train[i] for i in sample_support_indices(len(train), shot, seed)]
                    name = f"{category}_k{shot}_s{seed}"
                    base = pc.register_product(name, support, margin=1.0)["threshold"]  # = leave-one-out 최대 점수
                    scores, maps = [], []
                    for path, _, _ in tests:
                        s, m = pc.score(load_image(path), pc.bank(name))
                        scores.append(s)
                        maps.append(m)
                    scores = np.array(scores)
                    amap = torch.from_numpy(np.stack(maps))
                    norm = lambda t: (t - t.min()) / (t.max() - t.min() + 1e-12)  # noqa: E731
                    run = {
                        "category": category, "K": shot, "seed": seed, "support": [p.name for p in support],
                        "loo_max_score": round(base, 3),
                        "image_AUROC": round(float(binary_auroc(norm(torch.from_numpy(scores)), torch.from_numpy(labels).int())), 4),
                        "pixel_AUROC": round(float(binary_auroc(norm(amap).flatten(), masks.flatten())), 4),
                        "normal_score_max": round(float(scores[~labels].max()), 3),
                        "margins": {str(m): rates(scores, labels, base * m) for m in MARGINS},
                    }
                    runs.append(run)
                    print(f"{name}: AUROC {run['image_AUROC']}/{run['pixel_AUROC']}  "
                          + "  ".join(f"x{m}: FPR {r['FPR']:.2f} FNR {r['FNR']:.2f}" for m, r in run["margins"].items()), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 계수별 요약 (카테고리·K별 시드 평균)
    summary = []
    for category in CATEGORIES:
        for m in MARGINS:
            for shot in SHOTS + ["all"]:
                sel = [r for r in runs if r["category"] == category and (shot == "all" or r["K"] == shot)]
                row = {"category": category, "K": shot, "margin": m}
                for key in ["FPR", "FNR", "balanced_acc"]:
                    row[key] = round(float(np.mean([r["margins"][str(m)][key] for r in sel])), 4)
                summary.append(row)
    pick = [r for r in summary if r["category"] == SELECT_ON and r["K"] == "all"]
    best = max(pick, key=lambda r: (r["balanced_acc"], -r["FPR"], r["margin"]))
    chosen = best["margin"]
    check = {c: next(r for r in summary if r["category"] == c and r["K"] == "all" and r["margin"] == chosen) for c in CATEGORIES}
    out = {
        "rule": f"{SELECT_ON}에서 균형 정확도 평균 최대(같으면 FPR 낮은 쪽)인 계수를 고르고 다른 카테고리로 확인",
        "chosen_margin": chosen, "current_margin": 1.1, "at_chosen": check,
        "at_current": {c: next(r for r in summary if r["category"] == c and r["K"] == "all" and r["margin"] == 1.1)
                       for c in CATEGORIES},
        "summary": summary, "runs": runs,
    }
    metrics = PROJECT_ROOT / "outputs" / "metrics"
    (metrics / "deploy_threshold_margin.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(metrics / "deploy_threshold_margin.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\n선택한 여유 계수: x{chosen} (현재 x1.1)")
    for c, r in check.items():
        print(f"  {c}: FPR {r['FPR']:.3f}  FNR {r['FNR']:.3f}  균형 정확도 {r['balanced_acc']:.3f}")
    print(f"[saved] {metrics / 'deploy_threshold_margin.json'}")


if __name__ == "__main__":
    main()
