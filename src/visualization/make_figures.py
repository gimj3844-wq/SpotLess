"""
SpotLess - 보고서·PPT용 히트맵 비교 그림

1) heatmap_models_wood.png
   wood 결함 유형별 대표 이미지(각 유형의 000.png)에 대해 비지도 7종(Autoencoder 포함)의 이상 히트맵을 한 장에 나란히 놓는다.
   히트맵은 각 모델 학습 때 anomalib이 저장한 결과 이미지(results/<모델>/MVTecAD/wood/latest/images/)에서
   "Image + Anomaly Map" 칸만 잘라 쓰므로 재학습·재평가가 필요 없다. 흰 선은 정답 결함 영역.

2) regad_meta_vs_nometa_<카테고리>.png
   RegAD few-shot(정상 2장, seed 0 support — fewshot_eval.py와 같은 이미지)에서 메타학습 없음/있음 히트맵 비교.
   메타학습 체크포인트(results/RegAD/<카테고리>/k2/model.pt)가 있어야 한다. MPS에서 카테고리당 10초 안팎.

결과: outputs/figures/*.png (작은 PNG라 git에 함께 올린다)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/make_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metalearning.data import DATA_ROOT, load_category, sample_support_indices, to_float  # noqa: E402
from metalearning.regad_model import STNResNet18, regad_fewshot_scores  # noqa: E402
from models.common import RESULTS_ROOT  # noqa: E402

FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = "AppleGothic"  # macOS 기본 한글 폰트 (없으면 한글이 네모로 나옴)
plt.rcParams["axes.unicode_minus"] = False

# 표시 이름, results 폴더 이름 (보고서 표 순서)
MODELS = [
    ("FastFlow", "Fastflow"), ("PatchCore", "Patchcore"), ("PaDiM", "Padim"),
    ("WinCLIP", "WinClip"), ("EfficientAD", "EfficientAd"), ("Reverse Distillation", "ReverseDistillation"),
    ("Autoencoder", "Autoencoder"),
]
PANEL = 256        # anomalib 결과 이미지는 256x256 칸 4개 (원본 | 정답 | 히트맵 | 예측)
LABEL_ROWS = 48    # 각 칸 위쪽에 박힌 제목 글씨 영역은 잘라낸다 (모든 열을 같은 범위로 잘라 위치를 맞춤)


def defect_types(category: str) -> list[str]:
    types = sorted(p.name for p in (DATA_ROOT / category / "test").iterdir() if p.is_dir() and p.name != "good")
    return types + ["good"]


def load_mask(category: str, dtype: str, name: str, size: int) -> np.ndarray:
    if dtype == "good":
        return np.zeros((size, size), dtype=np.uint8)
    path = DATA_ROOT / category / "ground_truth" / dtype / f"{Path(name).stem}_mask.png"
    return (np.array(Image.open(path).convert("L").resize((size, size), Image.NEAREST)) > 127).astype(np.uint8)


def show(ax, img, mask=None, title=None) -> None:
    ax.imshow(img)
    if mask is not None and mask.any():
        ax.contour(mask, levels=[0.5], colors="white", linewidths=1.0)
    if title:
        ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def models_figure(category: str = "wood", name: str = "000.png") -> Path:
    rows = defect_types(category)
    cols = ["원본", "정답"] + [m for m, _ in MODELS]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.55 * len(cols), 1.4 * len(rows) + 0.6))
    for r, dtype in enumerate(rows):
        image = np.array(Image.open(DATA_ROOT / category / "test" / dtype / name).convert("RGB").resize((PANEL, PANEL)))
        mask = load_mask(category, dtype, name, PANEL)
        crop = slice(LABEL_ROWS, PANEL)
        show(axes[r, 0], image[crop], title=cols[0] if r == 0 else None)
        show(axes[r, 1], mask[crop] * 255, title=cols[1] if r == 0 else None)
        axes[r, 1].images[0].set_cmap("gray")
        axes[r, 0].set_ylabel(dtype, fontsize=10)
        for c, (label, folder) in enumerate(MODELS, start=2):
            result = np.array(Image.open(RESULTS_ROOT / folder / "MVTecAD" / category / "latest" / "images" / dtype / name).convert("RGB"))
            heat = result[:, 2 * PANEL : 3 * PANEL][crop]
            show(axes[r, c], heat, mask[crop], title=label if r == 0 else None)
    fig.suptitle(f"{category} 결함 유형별 이상 히트맵 비교 (흰 선 = 정답 결함 영역)", fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / f"heatmap_models_{category}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def regad_maps(stn: STNResNet18, data: dict, support_idx: list[int], device: str) -> np.ndarray:
    maps = regad_fewshot_scores(stn, to_float(data["train_images"][support_idx]), to_float(data["test_images"]), device).numpy()
    # 테스트셋 전체 기준으로 같은 척도에 맞춘다. 최댓값 대신 상위 0.5% 지점에서 자르는 건 극단값 몇 개가 나머지를 다 파랗게 만드는 것을 막기 위함
    lo, hi = maps.min(), np.percentile(maps, 99.5)
    return np.clip((maps - lo) / (hi - lo + 1e-12), 0, 1)


def regad_figure(category: str, device: str, shot: int = 2, seed: int = 0) -> Path:
    data = load_category(category)
    support_idx = sample_support_indices(len(data["train_names"]), shot, seed)
    nometa = STNResNet18(pretrained=True).to(device).eval()
    meta = STNResNet18(pretrained=True)
    meta.load_state_dict(torch.load(RESULTS_ROOT / "RegAD" / category / f"k{shot}" / "model.pt", map_location="cpu")["STN"])
    meta = meta.to(device).eval()
    maps = {"메타학습 없음": regad_maps(nometa, data, support_idx, device), "메타학습 (RegAD)": regad_maps(meta, data, support_idx, device)}

    rows = defect_types(category)
    support = [data["train_images"][i].permute(1, 2, 0).numpy() for i in support_idx]
    cols = ["원본", "정답"] + list(maps)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.0 * len(cols), 1.9 * len(rows) + 0.8))
    for r, dtype in enumerate(rows):
        i = data["test_names"].index(f"{dtype}/000.png")
        image = data["test_images"][i].permute(1, 2, 0).numpy()
        mask = data["test_masks"][i].numpy()
        show(axes[r, 0], image, title=cols[0] if r == 0 else None)
        show(axes[r, 1], mask * 255, title=cols[1] if r == 0 else None)
        axes[r, 1].images[0].set_cmap("gray")
        axes[r, 0].set_ylabel(dtype, fontsize=10)
        for c, (label, m) in enumerate(maps.items(), start=2):
            show(axes[r, c], image, title=label if r == 0 else None)
            axes[r, c].imshow(m[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            if mask.any():
                axes[r, c].contour(mask, levels=[0.5], colors="white", linewidths=1.0)
    names = ", ".join(data["train_names"][i] for i in support_idx)
    fig.suptitle(f"{category}: 정상 {shot}장({names})만으로 적응한 RegAD 히트맵 (흰 선 = 정답 결함 영역)", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / f"regad_meta_vs_nometa_{category}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    # 참고용으로 support 이미지도 같이 저장 (PPT에 "이 2장만 보고 판단" 설명할 때 사용)
    sfig, saxes = plt.subplots(1, shot, figsize=(2.0 * shot, 2.2))
    for ax, img, n in zip(np.atleast_1d(saxes), support, names.split(", ")):
        show(ax, img, title=n)
    sfig.suptitle(f"{category} support (정상 {shot}장)", fontsize=10)
    sfig.tight_layout()
    sfig.savefig(FIG_DIR / f"regad_support_{category}.png", dpi=110)
    plt.close(sfig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[saved] {models_figure('wood')}")
    for category in ["tile", "wood"]:
        print(f"[saved] {regad_figure(category, device)}")


if __name__ == "__main__":
    main()
