"""
SpotLess - few-shot 전이 평가: 메타러닝(RegAD) vs 메타러닝 없는 비교군

대상 카테고리(메타학습에 쓰지 않은 held-out)의 정상 이미지 K장만 주고 적응시킨 뒤, 그 카테고리 테스트셋 전체로 평가한다.
모든 방법은 같은 (seed, K)에 대해 같은 support K장을 쓴다 (metalearning.data.sample_support_indices).

방법
  - regad_meta    : RegAD 메타학습 모델 (대상을 뺀 14개 카테고리로 학습) + K장 증강 → 위치별 가우시안 (재학습 없음)
  - regad_nometa  : 같은 구조·같은 적응 절차, 메타학습만 뺀 것 (ImageNet ResNet-18 + 항등 STN) → 메타러닝 효과 분리용 ablation
  - patchcore_kshot : anomalib PatchCore(WideResNet-50)를 K장으로 메모리 뱅크 구축 (K장이라 coreset 축소 없이 전부 사용)
  - patchcore_mnv3_kshot : 같은 절차, 백본만 경량화 1단계의 MobileNetV3-Large (층 blocks.2·blocks.4) → 대시보드 탑재 후보 확인용
  - regad_meta_bank      : RegAD 메타학습 특징 + PatchCore식 메모리 뱅크 (위치별 가우시안 대신 최근접 거리, 13주차)
                           support K장 특징을 증강 없이 전부 사용 (patchcore_kshot과 같은 방식)
  - regad_meta_bank_aug  : 같은 특징, RegAD 증강(K×22장) 후 greedy coreset으로 regad_meta_bank와 같은 행 수로 축소
                           → 같은 크기에서 증강이 도움이 되는지
  - regad_nometa_bank    : 메타학습 없는 특징(ImageNet ResNet-18 + 항등 STN) + 메모리 뱅크(증강 없음) → 메타학습 효과
                           세 방법 모두 K=2 메타학습 모델 하나를 공용으로 쓴다 (12주차 결론). 이상 지도 = 위치별 최근접 L2 거리
                           → 224 업샘플 → σ=4 블러, 이미지 점수 = 최댓값 (RegAD와 같은 후처리)
  - padim_kshot     : anomalib PaDiM(ResNet-18)를 K장으로 가우시안 추정
  - winclip_kshot   : anomalib WinCLIP few-shot (K장을 참조 이미지로 사용)

지표: Image/Pixel AUROC·F1. F1은 기존 실험과 같이 테스트셋 기준 최적 임계값(adaptive) → 낙관적인 값.
입력 크기는 RegAD 224 (원본 설정), anomalib 모델은 각자 기본값(256 / WinCLIP 240).

결과: outputs/metrics/metalearning_fewshot_<카테고리>_k<K>.json
  같은 파일에 방법별로 누적 저장하므로, 비교군과 RegAD 메타학습 결과를 따로 돌려도 합쳐진다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/metalearning/fewshot_eval.py --target tile --methods regad_nometa patchcore_kshot padim_kshot winclip_kshot
    python src/metalearning/fewshot_eval.py --target tile --methods regad_meta   # 메타학습 후
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch import seed_everything
from torchmetrics.functional.classification import binary_auroc

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomalib.data import MVTecAD  # noqa: E402
from anomalib.engine import Engine  # noqa: E402
from anomalib.models import Padim, Patchcore, WinClip  # noqa: E402

from metalearning.data import DATA_ROOT, MVTEC_CATEGORIES, load_category, sample_support_indices, to_float  # noqa: E402
from metalearning.regad_model import (  # noqa: E402
    STNResNet18, augment_support, image_scores_from_maps, regad_fewshot_scores, registered_embedding)
from models.common import METRICS_DIR, RESULTS_ROOT  # noqa: E402
from models.resnet_supervised import adaptive_f1  # noqa: E402

ALL_METHODS = ["regad_meta", "regad_nometa", "patchcore_kshot", "patchcore_mnv3_kshot", "padim_kshot", "winclip_kshot",
               "regad_meta_bank", "regad_meta_bank_aug", "regad_nometa_bank"]
BANK_METHODS = {"regad_meta_bank": ("regad_meta", False), "regad_meta_bank_aug": ("regad_meta", True),
                "regad_nometa_bank": ("regad_nometa", False)}
METRIC_KEYS = ["image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"]


# ---------------------------------------------------------------------------
# RegAD 계열
# ---------------------------------------------------------------------------
def load_regad(ckpt: Path | None, device: str) -> STNResNet18:
    stn = STNResNet18(pretrained=True)
    if ckpt is not None:
        stn.load_state_dict(torch.load(ckpt, map_location="cpu")["STN"])
    return stn.to(device).eval()


def eval_regad(stn: STNResNet18, data: dict, support_idx: list[int], device: str) -> dict:
    support = to_float(data["train_images"][support_idx])
    query = to_float(data["test_images"])
    start = time.perf_counter()
    maps = regad_fewshot_scores(stn, support, query, device)
    seconds = time.perf_counter() - start
    # 원본과 같이 전체 min-max로 0~1 정규화 (순위 불변). torchmetrics는 0~1 밖의 점수에 sigmoid를 씌워
    # 마할라노비스 거리(수십 단위)가 전부 1로 포화되므로, 정규화 없이는 AUROC가 0.5로 나온다
    maps = (maps - maps.min()) / (maps.max() - maps.min() + 1e-12)
    labels = data["test_labels"]
    pix_scores, pix_target = maps.flatten(), data["test_masks"].flatten().int()
    scores = image_scores_from_maps(maps)
    return {
        "image_AUROC": float(binary_auroc(scores, labels)),
        "image_F1Score": adaptive_f1(scores, labels)[0],
        "pixel_AUROC": float(binary_auroc(pix_scores, pix_target)),
        "pixel_F1Score": adaptive_f1(pix_scores, pix_target)[0],
        "adapt_and_test_seconds": round(seconds, 1),
    }


@torch.no_grad()
def eval_regad_bank(stn: STNResNet18, data: dict, support_idx: list[int], device: str, augment: bool) -> dict:
    """RegAD 특징 + PatchCore식 메모리 뱅크. 위치별 가우시안(2.4 GB) 대신 정상 패치 특징 집합과의 최근접 거리."""
    from scipy.ndimage import gaussian_filter
    from anomalib.models.components import KCenterGreedy

    support = to_float(data["train_images"][support_idx])
    query = to_float(data["test_images"])
    start = time.perf_counter()
    s_emb = registered_embedding(stn, support, device)  # (K, 448, 56, 56)
    c = s_emb.shape[1]
    bank = s_emb.permute(0, 2, 3, 1).reshape(-1, c)  # 증강 없음: K × 3136행
    rows = bank.shape[0]
    if augment:  # RegAD 증강(K×22장) → 같은 행 수로 coreset 축소
        a_emb = registered_embedding(stn, augment_support(support), device)
        full = a_emb.permute(0, 2, 3, 1).reshape(-1, c)
        bank = KCenterGreedy(embedding=full.to(device), sampling_ratio=rows / full.shape[0]).sample_coreset().cpu()
    bank_dev = bank.to(device)
    q_emb = registered_embedding(stn, query, device)  # (N, 448, 56, 56)
    n, _, h, w = q_emb.shape
    dists = []
    for i in range(n):
        q = q_emb[i].permute(1, 2, 0).reshape(-1, c).to(device)
        d = torch.cdist(q, bank_dev).min(dim=1).values
        dists.append(d.reshape(1, 1, h, w).cpu())
    dist = torch.cat(dists)
    maps = F.interpolate(dist, size=224, mode="bilinear", align_corners=False).squeeze(1).numpy()
    for i in range(maps.shape[0]):
        maps[i] = gaussian_filter(maps[i], sigma=4)
    maps = torch.from_numpy(maps)
    seconds = time.perf_counter() - start
    maps = (maps - maps.min()) / (maps.max() - maps.min() + 1e-12)  # eval_regad와 같은 이유로 0~1 정규화
    labels = data["test_labels"]
    pix_scores, pix_target = maps.flatten(), data["test_masks"].flatten().int()
    scores = image_scores_from_maps(maps)
    return {
        "image_AUROC": float(binary_auroc(scores, labels)),
        "image_F1Score": adaptive_f1(scores, labels)[0],
        "pixel_AUROC": float(binary_auroc(pix_scores, pix_target)),
        "pixel_F1Score": adaptive_f1(pix_scores, pix_target)[0],
        "adapt_and_test_seconds": round(seconds, 1),
        "memory_bank_rows": int(bank.shape[0]),
        "memory_bank_MB": round(bank.numel() * 4 / 2**20, 2),
    }


# ---------------------------------------------------------------------------
# anomalib 비교군: train(정상)을 support K장으로 줄인 데이터모듈
# ---------------------------------------------------------------------------
class KShotMVTecAD(MVTecAD):
    """train/good을 지정한 파일 이름(support K장)만 남긴 MVTecAD. _setup에서 거르므로 재-setup에도 유지된다."""

    def __init__(self, support_names: list[str], **kwargs) -> None:
        self.support_names = set(support_names)
        super().__init__(**kwargs)

    def _setup(self, _stage=None) -> None:
        super()._setup(_stage)
        df = self.train_data.samples
        keep = df["image_path"].map(lambda p: Path(p).name in self.support_names)
        self.train_data.samples = df[keep].reset_index(drop=True)
        assert len(self.train_data.samples) == len(self.support_names), "support 이미지 매칭 실패"


USE_AUPRO = False  # --aupro: anomalib 비교군에 AUPRO(FPR 0.3까지 영역 단위 PRO 곡선 면적)를 추가 (13주차 metal_nut)


def evaluator_with_aupro():
    from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score
    return Evaluator(test_metrics=[
        AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
        F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
        AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
        F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_", strict=False),
        AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
    ])


def build_anomalib_model(method: str, target: str, shot: int):
    extra = {"evaluator": evaluator_with_aupro()} if USE_AUPRO else {}
    if method == "patchcore_kshot":
        return Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), coreset_sampling_ratio=1.0,
                         num_neighbors=9, visualizer=False, **extra)
    if method == "patchcore_mnv3_kshot":
        # 층은 backbone_coreset.py와 같음 (입력 256 기준 32×32·16×16 특징맵으로 ResNet layer2·layer3과 해상도를 맞춤)
        return Patchcore(backbone="mobilenetv3_large_100", layers=("blocks.2", "blocks.4"), coreset_sampling_ratio=1.0,
                         num_neighbors=9, visualizer=False, **extra)
    if method == "padim_kshot":
        return Padim(backbone="resnet18", visualizer=False)
    if method == "winclip_kshot":
        return WinClip(class_name=target, k_shot=shot, visualizer=False)
    raise ValueError(method)


def eval_anomalib(method: str, target: str, shot: int, support_names: list[str], device: str) -> dict:
    datamodule = KShotMVTecAD(
        support_names=support_names, root=str(DATA_ROOT), category=target,
        train_batch_size=max(shot, 1), eval_batch_size=16, num_workers=0,
    )
    model = build_anomalib_model(method, target, shot)
    workdir = Path(tempfile.mkdtemp(prefix=f"fewshot_{method}_"))
    try:
        # anomalib은 체크포인트 콜백을 강제로 붙이므로, 임시 폴더에 저장하게 두고 끝나면 폴더째 지운다
        engine = Engine(default_root_dir=workdir, accelerator=device, devices=1, logger=False)
        start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        result = engine.test(model=model, datamodule=datamodule)[0]
        seconds = time.perf_counter() - start
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    out = {k: float(result[k]) for k in METRIC_KEYS + ["pixel_AUPRO"] if k in result}
    out["adapt_and_test_seconds"] = round(seconds, 1)
    if method.startswith("patchcore"):
        bank = model.model.memory_bank  # 탑재 크기 비교용: K장으로 만든 메모리 뱅크
        out["memory_bank_MB"] = round(bank.numel() * bank.element_size() / 2**20, 3)
    return out


# ---------------------------------------------------------------------------
# 기존 결과 (K=0 / 전체 데이터) 참고용
# ---------------------------------------------------------------------------
def reference_results(target: str) -> dict:
    refs = {}
    candidates = {
        "tile": {"zero_shot_transfer_from_wood": ["patchcore", "padim", "fastflow", "reverse_distillation"],
                 "winclip_zero_shot": "winclip_transfer_tile"},
        "wood": {"full_data_247": ["patchcore", "padim", "fastflow", "reverse_distillation"],
                 "winclip_zero_shot": "winclip_wood"},
    }.get(target, {})
    for group, names in candidates.items():
        files = [names] if isinstance(names, str) else [
            f"{n}_transfer_tile" if target == "tile" else f"{n}_wood" for n in names]
        refs[group] = {}
        for f in files:
            path = METRICS_DIR / f"{f}.json"
            if path.exists():
                m = json.loads(path.read_text())["metrics"]
                refs[group][f] = {k: round(float(m[k]), 4) for k in METRIC_KEYS if k in m}
    return refs


def summarize(per_seed: list[dict]) -> dict:
    keys = [k for k in per_seed[0] if isinstance(per_seed[0][k], float | int)]
    return {
        "mean": {k: round(float(np.mean([r[k] for r in per_seed])), 4) for k in keys},
        "std": {k: round(float(np.std([r[k] for r in per_seed])), 4) for k in keys},
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, choices=MVTEC_CATEGORIES)
    parser.add_argument("--shots", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--meta-ckpt", type=Path, default=None,
                        help="RegAD 메타학습 체크포인트 (기본: results/RegAD/<target>/k2/model.pt)")
    parser.add_argument("--aupro", action="store_true", help="anomalib 비교군에 AUPRO 지표 추가")
    args = parser.parse_args()
    global USE_AUPRO
    USE_AUPRO = args.aupro

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    data = load_category(args.target)
    meta_ckpt = args.meta_ckpt or RESULTS_ROOT / "RegAD" / args.target / "k2" / "model.pt"
    regad_models = {}
    if "regad_meta" in args.methods or any(BANK_METHODS.get(m, ("",))[0] == "regad_meta" for m in args.methods):
        if not meta_ckpt.exists():
            raise FileNotFoundError(f"메타학습 체크포인트가 없습니다: {meta_ckpt} (train_regad.py 먼저 실행)")
        regad_models["regad_meta"] = load_regad(meta_ckpt, device)
    if "regad_nometa" in args.methods or "regad_nometa_bank" in args.methods:
        regad_models["regad_nometa"] = load_regad(None, device)

    for shot in args.shots:
        out_path = METRICS_DIR / f"metalearning_fewshot_{args.target}_k{shot}.json"
        payload = json.loads(out_path.read_text()) if out_path.exists() else {
            "target": args.target, "shot": shot, "seeds": args.seeds,
            "protocol": "대상 카테고리 train/good에서 seed별로 K장을 뽑아 적응, 대상 테스트셋 전체로 평가. "
                        "모든 방법이 같은 support를 사용. F1은 테스트셋 기준 adaptive 임계값.",
            "test_images": len(data["test_labels"]), "methods": {},
        }
        for method in args.methods:
            per_seed = []
            for seed in args.seeds:
                seed_everything(seed, workers=True)
                idx = sample_support_indices(len(data["train_names"]), shot, seed)
                names = [data["train_names"][i] for i in idx]
                print(f"[{args.target} K={shot} seed={seed}] {method} (support: {', '.join(names)})", flush=True)
                if method in BANK_METHODS:
                    base, augment = BANK_METHODS[method]
                    r = eval_regad_bank(regad_models[base], data, idx, device, augment)
                elif method in regad_models:
                    r = eval_regad(regad_models[method], data, idx, device)
                else:
                    r = eval_anomalib(method, args.target, shot, names, device)
                r["seed"], r["support"] = seed, names
                print("    " + ", ".join(f"{k}={r[k]:.4f}" for k in METRIC_KEYS) + f" ({r['adapt_and_test_seconds']}s)", flush=True)
                per_seed.append(r)
            payload["methods"][method] = summarize(per_seed)
            if method == "regad_meta" or BANK_METHODS.get(method, ("",))[0] == "regad_meta":
                payload["methods"][method]["checkpoint"] = str(meta_ckpt.relative_to(PROJECT_ROOT))
            payload["reference"] = reference_results(args.target)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
