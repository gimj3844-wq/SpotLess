"""
SpotLess - wood 카테고리 전처리/증강 파이프라인 (5주차)

anomalib 2.x는 모델의 PreProcessor가 Resize·Normalize를 자동으로 처리하므로,
여기서는 "증강(augmentation)"만 다룬다 — Resize/Normalize를 직접 넣으면 모델의
전처리와 충돌하니 넣지 않는다.

증강 방침 (질감 보존 / 비파괴적 증강):
  - 미세 회전: ±5도 (카메라 각도의 미세한 오차만 반영, 텍스처가 잘리거나 왜곡되지 않는 범위)
  - 밝기·대비: ±10% (조명 변화만 반영)
  - 색조(hue)·채도(saturation)는 건드리지 않음
    → wood 카테고리의 실제 결함 유형 중 하나가 "color"이기 때문에, 색을 많이
      바꾸는 증강을 쓰면 모델이 정상 변형과 실제 결함을 혼동할 수 있다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/preprocessing/augment.py
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
from torchvision.transforms import v2

from anomalib.data import MVTecAD

plt.rcParams["font.family"] = "AppleGothic"  # macOS 한글 깨짐 방지
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# 경로 설정 (CLAUDE.md의 폴더 구조 기준)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
DATA_ROOT = Path(os.getenv("SPOTLESS_DATA_ROOT", str(PROJECT_ROOT / "data" / "MVTec")))
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_exploration"

CATEGORY = "wood"

# ---------------------------------------------------------------------------
# 증강 정의 (train에만 적용, val/test는 원본 그대로 평가)
# ---------------------------------------------------------------------------
train_augmentations = v2.Compose(
    [
        v2.RandomRotation(degrees=5),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
    ]
)


def get_wood_datamodule(
    root: Path = DATA_ROOT,
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    num_workers: int = 4,
) -> MVTecAD:
    """wood 카테고리용 anomalib 데이터모듈을 생성한다.

    첫 실행 시 MVTec AD 전체(~5GB)를 root 아래에 자동으로 다운로드한다.
    """
    return get_datamodule(CATEGORY, root, train_batch_size, eval_batch_size, num_workers)


def get_datamodule(
    category: str,
    root: Path = DATA_ROOT,
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    num_workers: int = 4,
) -> MVTecAD:
    """임의의 MVTec AD 카테고리용 데이터모듈 (전이 검증용). 증강 방침은 wood와 동일."""
    datamodule = MVTecAD(
        root=str(root),
        category=category,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        train_augmentations=train_augmentations,
        val_augmentations=None,  # 검증/평가는 증강 없이 원본으로
        test_augmentations=None,
    )
    return datamodule


# ---------------------------------------------------------------------------
# 동작 확인 + 시각화 (문지은 - 카테고리 샘플 비교 역할과 연결)
# ---------------------------------------------------------------------------
def _tensor_to_image(tensor):
    """CHW 텐서를 matplotlib에 바로 그릴 수 있는 HWC numpy 배열로 변환."""
    img = tensor.detach().cpu().clone()
    img = img.clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def save_sample_grid(datamodule: MVTecAD, out_path: Path, n: int = 4) -> None:
    """정상(train) / 결함(test) 샘플을 나란히 저장해서 눈으로 확인할 수 있게 한다."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_batch = next(iter(datamodule.train_dataloader()))
    test_batch = next(iter(datamodule.test_dataloader()))

    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    for i in range(n):
        axes[0, i].imshow(_tensor_to_image(train_batch["image"][i]))
        axes[0, i].set_title("normal (train)")
        axes[0, i].axis("off")

        axes[1, i].imshow(_tensor_to_image(test_batch["image"][i]))
        label = "defect" if test_batch["gt_label"][i] == 1 else "normal"
        axes[1, i].set_title(f"test ({label})")
        axes[1, i].axis("off")

    fig.suptitle(f"MVTec AD - {CATEGORY}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[saved] 샘플 비교 이미지 -> {out_path}")


def save_augmentation_preview(datamodule: MVTecAD, out_path: Path, n: int = 4) -> None:
    """같은 이미지에 증강을 여러 번 적용해서, 텍스처가 훼손되지 않는지 눈으로 확인."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_batch = next(iter(datamodule.train_dataloader()))
    base_image = train_batch["image"][0]

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    for i in range(n):
        augmented = train_augmentations(base_image)
        axes[i].imshow(_tensor_to_image(augmented))
        axes[i].set_title(f"augmented #{i + 1}")
        axes[i].axis("off")

    fig.suptitle(f"증강 미리보기 (RandomRotation ±5°, ColorJitter 0.1) - {CATEGORY}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[saved] 증강 전/후 미리보기 -> {out_path}")


def main() -> None:
    datamodule = get_wood_datamodule()

    print(f"[1/4] MVTec AD ({CATEGORY}) 데이터 다운로드 확인 중... (root={DATA_ROOT})")
    datamodule.prepare_data()
    datamodule.setup()

    train_loader = datamodule.train_dataloader()
    test_loader = datamodule.test_dataloader()
    print(f"[2/4] train(정상) 이미지 수: {len(train_loader.dataset)}")
    print(f"[2/4] test(정상+결함) 이미지 수: {len(test_loader.dataset)}")

    batch = next(iter(train_loader))
    print(f"[3/4] 배치 텐서 shape: {batch['image'].shape}")  # (B, 3, H, W)

    print("[4/4] 샘플 이미지·증강 미리보기 저장 중...")
    save_sample_grid(datamodule, OUTPUT_DIR / f"{CATEGORY}_samples.png")
    save_augmentation_preview(datamodule, OUTPUT_DIR / f"{CATEGORY}_augmentation_preview.png")

    print("\n완료. outputs/data_exploration/ 폴더에서 이미지를 확인하세요.")


if __name__ == "__main__":
    main()


