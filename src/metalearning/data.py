"""
SpotLess - 메타러닝용 MVTec AD 데이터 (15개 카테고리, 224x224 캐시)

RegAD 메타학습은 대상 카테고리를 뺀 14개 카테고리의 정상 이미지(약 3,400장)를 매 에폭 여러 번 읽는다.
원본 PNG(최대 1024x1024)를 매번 디코딩하면 그게 병목이라, 카테고리별로 224x224 uint8 텐서로
한 번만 변환해 data/processed/regad_224/<카테고리>.pt에 저장해 두고 재사용한다 (전체 약 0.6GB).

전처리는 RegAD 원본과 같다: Resize(224, LANCZOS) + [0,1] 스케일, ImageNet 정규화 없음.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
DATA_ROOT = PROJECT_ROOT / "data" / "MVTec"
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "regad_224"
IMAGE_SIZE = 224

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


def _load(path: Path, mode: str, resample) -> torch.Tensor:
    img = Image.open(path).convert(mode).resize((IMAGE_SIZE, IMAGE_SIZE), resample)
    arr = torch.from_numpy(np.array(img))
    return arr.permute(2, 0, 1).contiguous() if arr.ndim == 3 else arr


def _build(category: str) -> dict:
    root = DATA_ROOT / category
    train_paths = sorted((root / "train" / "good").glob("*.png"))
    test_paths, labels, types, masks = [], [], [], []
    for type_dir in sorted(p for p in (root / "test").iterdir() if p.is_dir()):
        for path in sorted(type_dir.glob("*.png")):
            test_paths.append(path)
            types.append(type_dir.name)
            if type_dir.name == "good":
                labels.append(0)
                masks.append(torch.zeros(IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8))
            else:
                labels.append(1)
                mask_path = root / "ground_truth" / type_dir.name / f"{path.stem}_mask.png"
                masks.append((_load(mask_path, "L", Image.NEAREST) > 127).to(torch.uint8))
    return {
        "category": category,
        "train_images": torch.stack([_load(p, "RGB", Image.LANCZOS) for p in train_paths]),
        "train_names": [p.name for p in train_paths],
        "test_images": torch.stack([_load(p, "RGB", Image.LANCZOS) for p in test_paths]),
        "test_labels": torch.tensor(labels),
        "test_masks": torch.stack(masks),
        "test_types": types,
        "test_names": [f"{t}/{p.name}" for t, p in zip(types, test_paths)],
    }


def load_category(category: str) -> dict:
    """카테고리 하나의 train(정상)·test 텐서 (uint8). 캐시가 없으면 만든다."""
    cache = CACHE_DIR / f"{category}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    print(f"  캐시 생성 중: {category} (최초 1회)", flush=True)
    data = _build(category)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache)
    return data


def to_float(images: torch.Tensor) -> torch.Tensor:
    return images.float() / 255.0


def sample_support_indices(n_train: int, shot: int, seed: int) -> list[int]:
    """대상 카테고리 train/good에서 support K장 고르기. 모든 비교 방법이 같은 (seed, K)에 같은 이미지를 쓴다."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_train, size=shot, replace=False).tolist())
