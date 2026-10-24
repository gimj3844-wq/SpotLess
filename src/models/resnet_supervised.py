"""
SpotLess - 지도 학습 CNN(ResNet-18) 비교군 (8주차)

비지도 모델과 달리 "결함 이미지 + 라벨"로 정상/결함 이진 분류를 학습한다.
MVTec AD는 결함 이미지가 테스트셋(wood 60장)에만 있으므로, 비지도 모델과 같은
테스트 79장·같은 지표로 비교하기 위해 5-fold 교차검증 + out-of-fold(OOF) 예측을 쓴다.
  - 테스트 79장을 결함 유형별로 고르게 5묶음으로 나눔
  - 4묶음 + train 정상 247장으로 학습 → 남은 1묶음 예측, 5번 반복
  - 79장 모두 "자기를 학습에 쓰지 않은 모델"의 예측을 받으므로 79장 전체로 지표 계산 가능
  - 조기 종료 없이 고정 에폭 (테스트 묶음으로 모델 선택을 하지 않음)

히트맵: 분류 모델이라 픽셀 출력이 없으므로 Grad-CAM(layer4)으로 "판단 근거 영역"을 만들고,
이미지별로 0~1 정규화한 뒤 결함 확률을 곱해 Pixel AUROC/F1을 계산한다 (약지도 위치 추정).

F1: anomalib 비지도 모델과 같은 조건이 되도록 테스트셋에서 F1이 최대가 되는 임계값(adaptive)을 쓰고,
분류기 본래 기준인 확률 0.5 임계값 F1도 함께 기록한다.

--mode lodo (leave-one-defect-type-out): 결함 유형 하나를 학습에서 통째로 빼고, 그 유형으로만
평가한다. "처음 보는 결함"에 대한 지도 학습의 일반화를 확인하는 실험 (비지도 모델은 모든 결함이 처음 보는 결함).

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/resnet_supervised.py                 # 5-fold CV (기본 20에폭)
    python src/models/resnet_supervised.py --mode lodo     # 처음 보는 결함 유형 실험
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchmetrics.functional.classification import (  # noqa: E402
    binary_auroc,
    binary_f1_score,
    binary_precision_recall_curve,
)
from torchvision.transforms import v2  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import RESULTS_ROOT, SEED, print_results, save_metrics, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, DATA_ROOT, train_augmentations  # noqa: E402

BACKBONE = "resnet18"
IMAGE_SIZE = 256  # anomalib 비지도 모델 입력 크기와 동일
N_FOLDS = 5
IMAGENET_NORM = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
VIS_DIR = RESULTS_ROOT / "ResNet18Supervised" / "MVTecAD" / CATEGORY / "images"


# ---------------------------------------------------------------------------
# 데이터: 원본 파일을 256x256으로 한 번만 읽어 메모리에 둔다 (wood 전체 326장, 약 64MB)
# ---------------------------------------------------------------------------
def _load(path: Path, mode: str, resample) -> torch.Tensor:
    img = Image.open(path).convert(mode).resize((IMAGE_SIZE, IMAGE_SIZE), resample)
    arr = torch.from_numpy(np.array(img))
    return arr.permute(2, 0, 1) if arr.ndim == 3 else arr  # uint8


def load_samples(category: str = CATEGORY) -> list[dict]:
    """train/good + test/* 전체. 각 샘플: image(uint8 CHW), mask(uint8 HW), label, defect_type, split."""
    root = DATA_ROOT / category
    samples = []
    for path in sorted((root / "train" / "good").glob("*.png")):
        samples.append({"path": path, "split": "train", "defect_type": "good", "label": 0})
    for type_dir in sorted((root / "test").iterdir()):
        if not type_dir.is_dir():
            continue
        for path in sorted(type_dir.glob("*.png")):
            label = 0 if type_dir.name == "good" else 1
            samples.append({"path": path, "split": "test", "defect_type": type_dir.name, "label": label})
    for s in samples:
        s["image"] = _load(s["path"], "RGB", Image.BILINEAR)
        if s["label"]:
            mask_path = root / "ground_truth" / s["defect_type"] / f"{s['path'].stem}_mask.png"
            s["mask"] = (_load(mask_path, "L", Image.NEAREST) > 127).to(torch.uint8)
        else:
            s["mask"] = torch.zeros(IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8)
    return samples


class WoodDataset(Dataset):
    def __init__(self, samples: list[dict], train: bool) -> None:
        self.samples = samples
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        x = s["image"].float() / 255.0
        if self.train:
            x = train_augmentations(x)  # 비지도 모델과 같은 질감 보존 증강 (±5° 회전, 밝기·대비 ±10%)
        return IMAGENET_NORM(x), torch.tensor(float(s["label"]))


def assign_folds(test_samples: list[dict], n_folds: int = N_FOLDS) -> None:
    """결함 유형(정상 포함)별로 섞은 뒤 돌아가며 fold 번호를 매긴다 (층화 분할)."""
    rng = np.random.default_rng(SEED)
    by_type: dict[str, list[dict]] = {}
    for s in test_samples:
        by_type.setdefault(s["defect_type"], []).append(s)
    for group in by_type.values():
        order = rng.permutation(len(group))
        for rank, i in enumerate(order):
            group[i]["fold"] = rank % n_folds


# ---------------------------------------------------------------------------
# 모델 학습 / 예측 (+ Grad-CAM)
# ---------------------------------------------------------------------------
def train_classifier(train_samples: list[dict], device: str, epochs: int, batch_size: int) -> nn.Module:
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=1).to(device)
    n_pos = sum(s["label"] for s in train_samples)
    n_neg = len(train_samples) - n_pos
    # 정상이 결함보다 훨씬 많으므로(약 5:1) 결함 쪽 손실에 가중치를 준다
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loader = DataLoader(WoodDataset(train_samples, train=True), batch_size=batch_size, shuffle=True, num_workers=0)

    model.train()
    for epoch in range(epochs):
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x).squeeze(1), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"    epoch {epoch + 1}/{epochs} loss={total / len(train_samples):.4f}", flush=True)
    return model


def predict_with_gradcam(model: nn.Module, samples: list[dict], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """결함 확률(N,)과 Grad-CAM 히트맵(N,H,W)을 돌려준다. 히트맵 = 이미지별 0~1 정규화 CAM x 결함 확률."""
    model.eval()
    feats = {}
    fwd = model.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("act", o))
    bwd = model.layer4.register_full_backward_hook(lambda m, gi, go: feats.__setitem__("grad", go[0]))
    probs, maps = [], []
    loader = DataLoader(WoodDataset(samples, train=False), batch_size=16, shuffle=False, num_workers=0)
    try:
        for x, _ in loader:
            x = x.to(device)
            model.zero_grad()
            logits = model(x).squeeze(1)
            logits.sum().backward()
            weights = feats["grad"].mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * feats["act"]).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False).squeeze(1)
            flat = cam.flatten(1)
            lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
            cam = ((flat - lo) / (hi - lo + 1e-8)).view_as(cam)
            p = torch.sigmoid(logits).detach()
            probs.append(p.cpu())
            maps.append((cam * p[:, None, None]).detach().cpu())
    finally:
        fwd.remove()
        bwd.remove()
    return torch.cat(probs), torch.cat(maps)


# ---------------------------------------------------------------------------
# 지표 (anomalib과 같은 이름·정의)
# ---------------------------------------------------------------------------
def adaptive_f1(scores: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """F1이 최대가 되는 임계값과 그때의 F1 (anomalib F1AdaptiveThreshold와 같은 방식)."""
    precision, recall, thresholds = binary_precision_recall_curve(scores, target)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    best = int(torch.argmax(f1[:-1])) if len(thresholds) else 0
    return float(f1[best]), float(thresholds[best]) if len(thresholds) else 0.5


def compute_metrics(probs, maps, labels, masks) -> tuple[dict, float]:
    image_f1, _ = adaptive_f1(probs, labels)
    # 픽셀 지표: 79장 x 256 x 256 ≈ 520만 픽셀 → MPS ROC 오류를 피하려고 CPU에서 계산
    pix_scores, pix_target = maps.flatten(), masks.flatten().int()
    pixel_f1, pixel_threshold = adaptive_f1(pix_scores, pix_target)
    metrics = {
        "image_AUROC": float(binary_auroc(probs, labels)),
        "image_F1Score": image_f1,
        "pixel_AUROC": float(binary_auroc(pix_scores, pix_target)),
        "pixel_F1Score": pixel_f1,
        "image_F1Score_at_0.5": float(binary_f1_score(probs, labels, threshold=0.5)),
    }
    return metrics, pixel_threshold


def save_visualizations(samples, probs, maps, pixel_threshold) -> None:
    """anomalib 결과 이미지와 같은 4분할: 원본 / 정답 마스크 / 히트맵 / 예측 영역."""
    for s, p, m in zip(samples, probs, maps):
        out = VIS_DIR / s["defect_type"] / f"{s['path'].stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        img = s["image"].permute(1, 2, 0).numpy()
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        axes[0].imshow(img); axes[0].set_title("Image")
        axes[1].imshow(s["mask"].numpy(), cmap="gray"); axes[1].set_title("GT Mask")
        axes[2].imshow(img); axes[2].imshow(m.numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[2].set_title(f"Grad-CAM (p={float(p):.2f})")
        axes[3].imshow(img); axes[3].contour(m.numpy() >= pixel_threshold, colors="red", linewidths=1)
        axes[3].set_title("Pred Mask")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out, dpi=80)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 실험 모드
# ---------------------------------------------------------------------------
def run_cv(samples, device, epochs, batch_size) -> None:
    train_good = [s for s in samples if s["split"] == "train"]
    test = [s for s in samples if s["split"] == "test"]
    assign_folds(test)

    start = time.perf_counter()
    for fold in range(N_FOLDS):
        fold_train = train_good + [s for s in test if s["fold"] != fold]
        fold_test = [s for s in test if s["fold"] == fold]
        n_def = sum(s["label"] for s in fold_test)
        print(f"[fold {fold + 1}/{N_FOLDS}] 학습 {len(fold_train)}장 → 예측 {len(fold_test)}장 (결함 {n_def})")
        model = train_classifier(fold_train, device, epochs, batch_size)
        probs, maps = predict_with_gradcam(model, fold_test, device)
        for s, p, m in zip(fold_test, probs, maps):
            s["prob"], s["map"] = p, m
    fit_seconds = round(time.perf_counter() - start, 1)

    probs = torch.stack([s["prob"] for s in test])
    maps = torch.stack([s["map"] for s in test])
    labels = torch.tensor([s["label"] for s in test])
    masks = torch.stack([s["mask"] for s in test])
    metrics, pixel_threshold = compute_metrics(probs, maps, labels, masks)

    # 결함 유형별 Image AUROC (정상 19장 + 해당 유형) → LODO 결과와 비교용
    per_type = {}
    goods = [i for i, s in enumerate(test) if s["label"] == 0]
    for t in sorted({s["defect_type"] for s in test} - {"good"}):
        idx = goods + [i for i, s in enumerate(test) if s["defect_type"] == t]
        per_type[t] = round(float(binary_auroc(probs[idx], labels[idx])), 4)

    print_results(f"ResNet-18 지도 학습 ({N_FOLDS}-fold OOF)", [metrics])
    print("결함 유형별 Image AUROC:", per_type)
    save_visualizations(test, probs, maps, pixel_threshold)
    save_metrics(
        f"resnet18_supervised_{CATEGORY}.json",
        {
            "model": "ResNet18 supervised (binary classifier + Grad-CAM)",
            "backbone": BACKBONE,
            "category": CATEGORY,
            "protocol": f"{N_FOLDS}-fold stratified CV on test set, out-of-fold predictions on all {len(test)} test images",
            "train_images_per_fold": f"train/good {len(train_good)} + test {N_FOLDS - 1}/{N_FOLDS}",
            "epochs": epochs,
            "accelerator": device,
            "fit_seconds": fit_seconds,
            "per_defect_type_image_AUROC": per_type,
            "note": "image/pixel F1은 anomalib과 같은 adaptive 임계값, image_F1Score_at_0.5는 확률 0.5 기준",
        },
        [metrics],
    )
    print(f"시각화 -> {VIS_DIR}")


def run_lodo(samples, device, epochs, batch_size) -> None:
    train_good = [s for s in samples if s["split"] == "train"]
    test = [s for s in samples if s["split"] == "test"]
    test_good = [s for s in test if s["label"] == 0]
    defect_types = sorted({s["defect_type"] for s in test} - {"good"})

    results = {}
    start = time.perf_counter()
    for t in defect_types:
        held_out = [s for s in test if s["defect_type"] == t]
        train = train_good + [s for s in test if s["label"] == 1 and s["defect_type"] != t]
        eval_set = test_good + held_out
        print(f"[unseen={t}] 학습 {len(train)}장 (결함 {len(train) - len(train_good)}) → 평가 {len(eval_set)}장")
        model = train_classifier(train, device, epochs, batch_size)
        probs, maps = predict_with_gradcam(model, eval_set, device)
        labels = torch.tensor([s["label"] for s in eval_set])
        masks = torch.stack([s["mask"] for s in eval_set])
        results[t] = {
            "image_AUROC": round(float(binary_auroc(probs, labels)), 4),
            "pixel_AUROC": round(float(binary_auroc(maps.flatten(), masks.flatten().int())), 4),
            "detected_at_0.5": f"{int((probs[labels == 1] >= 0.5).sum())}/{int(labels.sum())}",
        }
        print(f"    → {results[t]}")
    fit_seconds = round(time.perf_counter() - start, 1)

    mean = {k: round(float(np.mean([r[k] for r in results.values()])), 4) for k in ("image_AUROC", "pixel_AUROC")}
    print_results("ResNet-18 처음 보는 결함 유형 (LODO 평균)", [mean])
    save_metrics(
        f"resnet18_supervised_lodo_{CATEGORY}.json",
        {
            "model": "ResNet18 supervised (binary classifier + Grad-CAM)",
            "backbone": BACKBONE,
            "category": CATEGORY,
            "protocol": "leave-one-defect-type-out: 결함 유형 하나를 학습에서 제외하고 test/good + 그 유형으로 평가",
            "epochs": epochs,
            "accelerator": device,
            "fit_seconds": fit_seconds,
            "per_unseen_type": results,
        },
        [mean],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cv", "lodo"], default="cv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = setup_run()
    print(f"데이터 로딩 중... ({CATEGORY}, {IMAGE_SIZE}x{IMAGE_SIZE})")
    samples = load_samples()
    print(f"mode={args.mode}, epochs={args.epochs}, device={device}")
    if args.mode == "cv":
        run_cv(samples, device, args.epochs, args.batch_size)
    else:
        run_lodo(samples, device, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
