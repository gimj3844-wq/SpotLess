"""
SpotLess - 대시보드 시연용 사진 세트 만들기

배포 모델(deploy/patchcore_mnv3, ONNX FP32)로 MVTec 테스트 사진을 미리 돌려 보고,
"정상은 확실히 정상, 결함은 확실히 결함 + 히트맵이 실제 결함 위치에 뜨는" 사진만 골라 모은다.
(발표 당일 엉뚱한 판정이 나올 위험을 줄이기 위한 시연용 선별 — 성능 평가가 아님. 성능은 outputs/metrics 참고)

시나리오
  1) wood      : 학습한 제품 (대시보드 기본 제품). 정상 → "정상", 결함 유형별 → "결함" + 히트맵
  2) tile      : 새 제품 가정. register/ 의 정상 2장으로 등록 → 결함 판정
  3) metal_nut : 물체형 새 제품. register/ 의 정상 8장으로 등록 + 대시보드 여유 계수 슬라이더 ×1.0
                 (물체형은 너트 방향 차이로 정상 점수 편차가 커서 기본 ×1.2면 결함을 77~95% 놓침. ×1.0이면
                  정상 8장 기준 FPR 0.00·FNR 0.14~0.15. wood와 반대 방향 — 판정 기준은 제품마다 조정이 필요하다는 근거)

선별 기준
  - 정상: 점수 ≤ 임계값 × 0.85
  - 결함: 점수 ≥ 임계값 × 1.15, 그리고 히트맵 상위 2% 픽셀 중 50% 이상이 실제 결함 영역(정답 마스크) 안
  - 새 제품 등록 사진: 학습 정상 사진 중 무작위 후보 10세트를 등록해 보고, 테스트 판정 정확도(균형 정확도)가 가장 높은 세트
  - 사진은 512×512 PNG로 저장하고, 저장한 파일을 다시 읽어 판정해 기준을 확인 (대시보드에 올리는 것과 같은 파일)

출력: outputs/demo_images/<카테고리>/{register,normal,defect_<유형>}/*.png,
      outputs/demo_images/demo_scores.csv, outputs/demo_images/contact_sheet_<카테고리>.png (확인용 미리보기)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/deploy/make_demo_set.py
"""

import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from deploy.patchcore_onnx import PatchCoreONNX, _load_mask  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MVTEC = PROJECT_ROOT / "data" / "MVTec"
OUT = PROJECT_ROOT / "outputs" / "demo_images"
SAVE_SIZE = 512
NORMAL_MAX, DEFECT_MIN, HIT_MIN, TOP_FRAC = 0.85, 1.15, 0.5, 0.02
N_NORMAL, N_PER_TYPE = 3, 2
SCENARIOS = [("wood", None, None), ("tile", 2, 1.2), ("metal_nut", 8, 1.0)]  # (카테고리, 등록 장수, 여유 계수; None = 기본 제품)
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


def test_items(cat: str) -> list[tuple[Path, str, Path | None]]:
    items = []
    for d in sorted((MVTEC / cat / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            mask = MVTEC / cat / "ground_truth" / d.name / f"{p.stem}_mask.png" if d.name != "good" else None
            items.append((p, d.name, mask))
    return items


def hit_ratio(heatmap: np.ndarray, mask: np.ndarray) -> float:
    """히트맵 상위 TOP_FRAC 픽셀 중 정답 결함 영역 안에 있는 비율."""
    flat = heatmap.ravel()
    k = max(1, int(len(flat) * TOP_FRAC))
    top = np.argpartition(flat, -k)[-k:]
    return float(mask.ravel()[top].mean())


def evaluate(pc: PatchCoreONNX, product: str, items: list) -> list[dict]:
    rows = []
    for path, dtype, mask in items:
        r = pc.predict(path, product)
        ratio = r["score"] / r["threshold"]
        hit = hit_ratio(r["heatmap"], _load_mask(mask)) if mask is not None else None
        rows.append({"path": path, "type": dtype, "mask": mask, "score": r["score"], "threshold": r["threshold"],
                     "ratio": ratio, "is_defect": r["is_defect"], "hit": hit, "heatmap": r["heatmap"]})
    return rows


def balanced_acc(rows: list[dict]) -> float:
    good = [r for r in rows if r["type"] == "good"]
    bad = [r for r in rows if r["type"] != "good"]
    return 0.5 * (np.mean([not r["is_defect"] for r in good]) + np.mean([r["is_defect"] for r in bad]))


def pick_register_set(pc: PatchCoreONNX, cat: str, k: int, margin: float, items: list) -> tuple[list[Path], list[dict]]:
    train = sorted((MVTEC / cat / "train" / "good").glob("*.png"))
    best = None
    for seed in range(10):
        cand = [train[i] for i in sorted(np.random.default_rng(seed).choice(len(train), k, replace=False))]
        pc.register_product(f"demo_{cat}", [Image.open(p) for p in cand], margin=margin, persist=False)
        rows = evaluate(pc, f"demo_{cat}", items)
        acc = balanced_acc(rows)
        print(f"  [{cat}] 등록 후보 seed {seed}: {[p.stem for p in cand]} 균형 정확도 {acc:.3f}")
        if best is None or acc > best[0]:
            best = (acc, cand, rows)
    return best[1], best[2]


def save_png(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.open(src).convert("RGB").resize((SAVE_SIZE, SAVE_SIZE), Image.BILINEAR).save(dst, optimize=True)


def contact_sheet(cat: str, picked: list[dict], out: Path) -> None:
    n = len(picked)
    cols = min(n, 6)
    nrows = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrows * 2, cols, figsize=(cols * 2.2, nrows * 4.6), facecolor="white")
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, r in enumerate(picked):
        row, col = (i // cols) * 2, i % cols
        img = np.asarray(Image.open(r["saved"]).convert("RGB").resize((256, 256)))
        axes[row, col].imshow(img)
        verdict = "결함" if r["is_defect"] else "정상"
        axes[row, col].set_title(f"{r['type']} · {verdict}\n점수/임계값 {r['ratio']:.2f}", fontsize=8,
                                 color="#c0392b" if r["is_defect"] else "#1e7d4f")
        axes[row + 1, col].imshow(img)
        axes[row + 1, col].imshow(r["heatmap"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
    fig.suptitle(f"{cat} 시연용 사진 (위: 원본·판정, 아래: 히트맵)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    pc = PatchCoreONNX()
    summary = []
    for cat, k, margin in SCENARIOS:
        print(f"[{cat}]")
        items = test_items(cat)
        product = cat
        if k is not None:
            reg, _ = pick_register_set(pc, cat, k, margin, items)
            for i, p in enumerate(reg):
                save_png(p, OUT / cat / "register" / f"normal_{i + 1}_{p.stem}.png")
            # 저장한 512 PNG로 다시 등록 (대시보드에서 올릴 파일과 똑같이)
            product = f"demo_{cat}"
            info = pc.register_product(product, sorted((OUT / cat / "register").glob("*.png")), margin=margin, persist=False)
            print(f"  등록 사진 {[p.stem for p in reg]}, 여유 계수 ×{margin}, 임계값 {info['threshold']:.2f}")
        # 후보 고르기 (원본 기준) → 512 PNG로 저장 → 저장본으로 다시 판정해 기준 확인
        rows = evaluate(pc, product, items)
        cands = sorted([r for r in rows if r["type"] == "good" and r["ratio"] <= NORMAL_MAX], key=lambda r: r["ratio"])
        chosen = cands[:N_NORMAL + 2]
        for dtype in sorted({r["type"] for r in rows} - {"good"}):
            ok = [r for r in rows if r["type"] == dtype and r["ratio"] >= DEFECT_MIN and r["hit"] >= HIT_MIN]
            chosen += sorted(ok, key=lambda r: -(r["hit"] * min(r["ratio"], 3)))[:N_PER_TYPE + 1]
        picked, count = [], {}
        for r in chosen:
            folder = "normal" if r["type"] == "good" else f"defect_{r['type']}"
            limit = N_NORMAL if r["type"] == "good" else N_PER_TYPE
            if count.get(folder, 0) >= limit:
                continue
            dst = OUT / cat / folder / f"{r['type']}_{r['path'].stem}.png"
            save_png(r["path"], dst)
            again = evaluate(pc, product, [(dst, r["type"], r["mask"])])[0]
            good_ok = again["ratio"] <= NORMAL_MAX if r["type"] == "good" else (
                again["ratio"] >= DEFECT_MIN and again["hit"] >= HIT_MIN)
            if not good_ok:
                dst.unlink()
                continue
            again["saved"] = dst
            picked.append(again)
            count[folder] = count.get(folder, 0) + 1
        for r in picked:
            summary.append({"category": cat, "product": product, "margin": margin or "", "file": str(r["saved"].relative_to(OUT)),
                            "type": r["type"], "verdict": "결함" if r["is_defect"] else "정상",
                            "score": round(r["score"], 2), "threshold": round(r["threshold"], 2),
                            "score_over_threshold": round(r["ratio"], 2),
                            "heatmap_hit": "" if r["hit"] is None else round(r["hit"], 2)})
        print(f"  선택 {len(picked)}장: " + ", ".join(f"{f} {c}" for f, c in sorted(count.items())))
        contact_sheet(cat, picked, OUT / f"contact_sheet_{cat}.png")
    with open(OUT / "demo_scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
