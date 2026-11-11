"""
SpotLess - 모델별 추론 속도·크기·오인식률 측정 (10주차 중간보고 트레이드오프용)

이미 학습해 둔 wood 체크포인트를 그대로 불러와 잰다 (재학습 없음).
  - anomalib 6종: results/<모델>/MVTecAD/wood/latest/weights/lightning/model.ckpt
  - RegAD (메타러닝 few-shot): results/RegAD/wood/k2/model.pt, support는 seed 0의 정상 2장
  - 지도학습 ResNet-18: 5-fold 모델은 저장하지 않아서 같은 구조로 속도·크기만 잰다 (가중치 값은 속도에 영향 없음)

지표 정의는 src/compression/backbone_coreset.py와 같다.
  - 추론 속도: 1장 기준 ms 중앙값 (전처리 제외). MPS(GPU)와 CPU 1스레드(저사양 기기 근사)
  - 크기: 추론에 필요한 state_dict(MB). PatchCore는 메모리 뱅크, PaDiM은 위치별 가우시안, RegAD는 위치별 가우시안 포함
  - 오인식률: FPR(정상 → 결함), FNR(결함 → 정상). 임계값은 테스트셋 기준(낙관적)
RegAD는 "적응"(support 2장 증강 → 가우시안 추정)과 "추론"(1장 점수 계산)을 나눠 잰다.

결과: outputs/metrics/benchmark_<모델>_wood.json (이미 있으면 건너뜀)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/evaluation/benchmark_models.py
    python src/evaluation/benchmark_models.py --models fastflow regad
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import timm
import torch
from anomalib.engine import Engine
from anomalib.models import EfficientAd, Fastflow, Padim, Patchcore, ReverseDistillation, WinClip

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from compression.backbone_coreset import error_rates, latency_ms, state_dict_mb  # noqa: E402
from metalearning.data import load_category, sample_support_indices, to_float  # noqa: E402
from metalearning.regad_model import (STNResNet18, augment_support, gaussian_scores,  # noqa: E402
                                      image_scores_from_maps, registered_embedding)
from models.autoencoder import Autoencoder  # noqa: E402
from models.common import METRICS_DIR, RESULTS_ROOT, setup_run  # noqa: E402
from models.resnet_supervised import adaptive_f1  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

# 이름: (anomalib 클래스, results 폴더, 입력 크기)
ANOMALIB = {
    "patchcore": (Patchcore, "Patchcore", 256),
    "padim": (Padim, "Padim", 256),
    "fastflow": (Fastflow, "Fastflow", 256),
    "efficientad": (EfficientAd, "EfficientAd", 256),
    "reverse_distillation": (ReverseDistillation, "ReverseDistillation", 256),
    "winclip": (WinClip, "WinClip", 240),
    "autoencoder": (Autoencoder, "Autoencoder", 256),
}
ALL = list(ANOMALIB) + ["regad", "resnet18_supervised"]
MPS = torch.backends.mps.is_available()


def bench_anomalib(name: str, accelerator: str) -> dict:
    cls, folder, size = ANOMALIB[name]
    ckpt = RESULTS_ROOT / folder / "MVTecAD" / CATEGORY / "latest" / "weights" / "lightning" / "model.ckpt"
    # 우리가 직접 학습해 저장한 체크포인트라 weights_only=False로 연다 (PyTorch 2.6+ 기본값 True는 anomalib 설정 객체를 못 읽음)
    model = cls.load_from_checkpoint(str(ckpt), map_location="cpu", weights_only=False)
    workdir = Path(tempfile.mkdtemp(prefix="bench_"))
    try:
        datamodule = get_wood_datamodule()
        engine = Engine(default_root_dir=workdir, accelerator=accelerator, devices=1, logger=False)
        # datamodule째로 넘긴다: WinCLIP처럼 임계값이 없는 모델은 predict 전에 검증을 돌려야 해서 val 로더가 필요 (predict 로더 = 테스트셋)
        predictions = engine.predict(model=model, datamodule=datamodule)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    torch_model = model.model
    return {
        "checkpoint": str(ckpt.resolve().relative_to(PROJECT_ROOT)),
        "input_size": size,
        "error_rates": error_rates(predictions),
        "size": {"params_M": round(sum(p.numel() for p in torch_model.parameters()) / 1e6, 2),
                 "state_dict_MB": round(state_dict_mb(torch_model), 2)},
        "latency_ms": {"mps": latency_ms(torch_model, "mps", size=size) if MPS else None,
                       "cpu_1thread": latency_ms(torch_model, "cpu", threads=1, reps=5, size=size)},
    }


def _time(fn, device: str, threads: int | None = None, reps: int = 1):
    """fn 실행 시간(ms) 중앙값과 마지막 결과."""
    prev = torch.get_num_threads()
    if threads:
        torch.set_num_threads(threads)
    times = []
    for _ in range(reps):
        if device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        out = fn()
        if device == "mps":
            torch.mps.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    torch.set_num_threads(prev)
    return sorted(times)[len(times) // 2], out


def _fit_gaussian(s_emb: torch.Tensor, eps: float = 0.01, chunk: int = 256) -> list:
    """gaussian_scores의 추정 부분만 떼어 낸 것 (같은 식). 적응 때 한 번만 계산해 두는 위치별 평균·역공분산."""
    n_s, c, h, w = s_emb.shape
    s = s_emb.view(n_s, c, h * w).permute(2, 0, 1)
    eye = torch.eye(c)
    stats = []
    for i in range(0, h * w, chunk):
        sc = s[i : i + chunk]
        mean = sc.mean(dim=1, keepdim=True)
        centered = sc - mean
        stats.append((mean, torch.linalg.inv(centered.transpose(1, 2) @ centered / (n_s - 1) + eps * eye)))
    return stats


def _score_one(stn, stats: list, image: torch.Tensor, device: str) -> torch.Tensor:
    """적응이 끝난 상태에서 1장 추론 = 특징 추출 + 마할라노비스 거리 (업샘플·블러 제외)."""
    q_emb = registered_embedding(stn, image, device)
    c, hw = q_emb.shape[1], q_emb.shape[2] * q_emb.shape[3]
    q = q_emb.view(1, c, hw).permute(2, 0, 1)
    out, i = [], 0
    for mean, cov_inv in stats:
        d = q[i : i + mean.shape[0]] - mean
        out.append(torch.einsum("pnc,pcd,pnd->pn", d, cov_inv, d))
        i += mean.shape[0]
    return torch.cat(out)


def bench_regad() -> dict:
    data = load_category(CATEGORY)
    idx = sample_support_indices(len(data["train_names"]), 2, seed=0)
    stn = STNResNet18(pretrained=True)
    stn.load_state_dict(torch.load(RESULTS_ROOT / "RegAD" / CATEGORY / "k2" / "model.pt", map_location="cpu")["STN"])
    support, query = to_float(data["train_images"][idx]), to_float(data["test_images"])
    result = {"checkpoint": f"results/RegAD/{CATEGORY}/k2/model.pt", "input_size": 224, "shot": 2,
              "support": [data["train_names"][i] for i in idx]}

    lat = {}
    for device, threads in [("mps", None), ("cpu", 1)]:
        if device == "mps" and not MPS:
            continue
        stn = stn.to(device).eval()
        key = "mps" if device == "mps" else "cpu_1thread"
        # 적응 = support 2장 증강(×22) → 특징 추출 → 위치별 가우시안 추정 (가우시안은 CPU 계산). 새 제품마다 한 번
        feat_ms, s_emb = _time(lambda: registered_embedding(stn, augment_support(support), device), device, threads)
        fit_ms, stats = _time(lambda: _fit_gaussian(s_emb), device, threads)
        # 추론 = 적응이 끝난 뒤 1장당 (특징 추출 + 거리 계산)
        one_ms, _ = _time(lambda: _score_one(stn, stats, query[:1], device), device, threads, reps=5)
        lat[key] = {"adapt_support_features": round(feat_ms, 1), "adapt_gaussian_fit": round(fit_ms, 1),
                    "adapt_total": round(feat_ms + fit_ms, 1), "per_image": round(one_ms, 1)}
    result["latency_ms"] = lat

    stn = stn.to("mps" if MPS else "cpu")
    maps = gaussian_scores(registered_embedding(stn, augment_support(support), "mps" if MPS else "cpu"),
                           registered_embedding(stn, query, "mps" if MPS else "cpu"), 224)
    scores = image_scores_from_maps((maps - maps.min()) / (maps.max() - maps.min() + 1e-12))
    _, threshold = adaptive_f1(scores, data["test_labels"])
    pred = scores >= threshold

    class _B:  # error_rates가 받는 형태에 맞춤
        gt_label, pred_label = data["test_labels"], pred
    result["error_rates"] = error_rates([_B])

    c, hw = 448, 56 * 56  # layer1~3 concat 채널, 56×56 위치
    gauss_mb = (hw * c * c + hw * c) * 4 / 2**20  # 위치별 역공분산 + 평균 (FP32)
    stn_mb = state_dict_mb(stn.cpu())
    result["size"] = {"params_M": round(sum(p.numel() for p in stn.parameters()) / 1e6, 2),
                      "network_MB": round(stn_mb, 2), "gaussian_stats_MB": round(gauss_mb, 1),
                      "state_dict_MB": round(stn_mb + gauss_mb, 1)}
    return result


def bench_supervised() -> dict:
    model = timm.create_model("resnet18", pretrained=False, num_classes=1)
    return {
        "note": "5-fold 모델은 저장하지 않아 같은 구조로 속도·크기만 측정. 오인식률은 resnet18_supervised_wood.json 참고",
        "input_size": 256,
        "size": {"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                 "state_dict_MB": round(state_dict_mb(model), 2)},
        "latency_ms": {"mps": latency_ms(model, "mps") if MPS else None,
                       "cpu_1thread": latency_ms(model, "cpu", threads=1, reps=10)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL, choices=ALL)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    accelerator = setup_run()
    for name in args.models:
        out = METRICS_DIR / f"benchmark_{name}_{CATEGORY}.json"
        if out.exists() and not args.force:
            print(f"[skip] {out.name}")
            continue
        print(f"\n=== {name} ===", flush=True)
        if name in ANOMALIB:
            r = bench_anomalib(name, accelerator)
        elif name == "regad":
            r = bench_regad()
        else:
            r = bench_supervised()
        r = {"model": name, "category": CATEGORY, **r,
             "note_common": "속도는 전처리 제외 1장 중앙값, 오인식률 임계값은 테스트셋 기준(낙관적)"}
        out.write_text(json.dumps(r, ensure_ascii=False, indent=2))
        print(json.dumps({k: r[k] for k in ("size", "latency_ms") if k in r}, ensure_ascii=False), flush=True)
        print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
