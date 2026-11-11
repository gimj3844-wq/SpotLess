"""
SpotLess - 경량화 1단계: PatchCore 백본 교체 × coreset 축소 (9주차)

CLAUDE.md 비교 축 2의 앞 두 단계를 소거법(ablation)으로 분리한다.
  백본: WideResNet-50 (기본) → ResNet-18 → MobileNetV3-Large
  coreset 비율: 10% (기본) → 5% → 1%
조합마다 정확도와 함께 중간보고용 트레이드오프 지표를 같이 잰다.
  - 오인식률: 정상인데 결함으로 판정(FPR), 결함인데 정상으로 판정(FNR). 임계값은 anomalib 기본(테스트셋 기준 F1 최적) → 낙관적
  - 크기: 메모리 뱅크(MB), 백본 가중치(MB), 전체 state_dict(MB)
  - 추론 속도: 256×256 1장 기준 ms (전처리 제외). MPS(GPU)와 CPU 1스레드(저사양 기기 근사) 두 가지

백본 층은 해상도가 같은 위치로 맞춘다 (입력 256 기준 32×32, 16×16 특징맵).
  ResNet 계열: layer2, layer3 / MobileNetV3: blocks.2, blocks.4

결과: outputs/metrics/compression_patchcore_<백본>_cs<비율>_wood.json
이미 결과 파일이 있는 조합은 건너뛰므로, 중간에 멈춰도 다시 실행하면 남은 것만 돈다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/compression/backbone_coreset.py                                  # 전체 9개 조합
    python src/compression/backbone_coreset.py --backbones resnet18 --ratios 0.1  # 일부만
"""

import argparse
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import METRICS_DIR, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

BACKBONES = {
    "wide_resnet50_2": ("layer2", "layer3"),
    "resnet18": ("layer2", "layer3"),
    "mobilenetv3_large_100": ("blocks.2", "blocks.4"),
}
RATIOS = [0.1, 0.05, 0.01]
METRIC_KEYS = ["image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"]


def tensor_mb(tensors) -> float:
    return sum(t.numel() * t.element_size() for t in tensors) / 2**20


def state_dict_mb(module: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.getbuffer().nbytes / 2**20


@torch.no_grad()
def latency_ms(module: torch.nn.Module, device: str, threads: int | None = None, reps: int = 20, warmup: int = 3,
               size: int = 256) -> float:
    """size×size 1장 추론 시간의 중앙값. 내용과 무관한 연산량 측정이라 정규화된 난수 입력을 쓴다."""
    prev_threads = torch.get_num_threads()
    if threads:
        torch.set_num_threads(threads)
    module = module.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    times = []
    for i in range(warmup + reps):
        sync()
        start = time.perf_counter()
        module(x)
        sync()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    torch.set_num_threads(prev_threads)
    return round(sorted(times)[len(times) // 2], 1)


def error_rates(predictions: list) -> dict:
    labels = torch.cat([b.gt_label.flatten() for b in predictions]).bool()
    preds = torch.cat([b.pred_label.flatten() for b in predictions]).bool()
    normal, defect = ~labels, labels
    return {
        "false_positive_rate": round(float((preds & normal).sum() / normal.sum()), 4),  # 정상 → 결함 오판
        "false_negative_rate": round(float((~preds & defect).sum() / defect.sum()), 4),  # 결함 → 정상 놓침
        "n_normal": int(normal.sum()), "n_defect": int(defect.sum()),
    }


def run(backbone: str, ratio: float, accelerator: str) -> dict:
    model = Patchcore(backbone=backbone, layers=BACKBONES[backbone], pre_trained=True,
                      coreset_sampling_ratio=ratio, num_neighbors=9, visualizer=False)
    datamodule = get_wood_datamodule()
    workdir = Path(tempfile.mkdtemp(prefix="compression_"))
    try:
        # anomalib이 체크포인트를 강제로 저장하므로 임시 폴더에 두고 끝나면 지운다 (PatchCore는 재구축이 몇 분이라 보관 불필요)
        engine = Engine(default_root_dir=workdir, accelerator=accelerator, devices=1, logger=False)
        start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        fit_seconds = time.perf_counter() - start
        metrics = engine.test(model=model, datamodule=datamodule)[0]
        predictions = engine.predict(model=model, dataloaders=datamodule.test_dataloader())
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    torch_model = model.model
    backbone_params = list(torch_model.feature_extractor.parameters())
    return {
        "model": "Patchcore", "category": CATEGORY, "backbone": backbone, "layers": list(BACKBONES[backbone]),
        "coreset_sampling_ratio": ratio, "accelerator": accelerator,
        "metrics": {k: round(float(metrics[k]), 4) for k in METRIC_KEYS},
        "error_rates": error_rates(predictions),
        "size": {
            "memory_bank_rows": int(torch_model.memory_bank.shape[0]),
            "memory_bank_dim": int(torch_model.memory_bank.shape[1]),
            "memory_bank_MB": round(tensor_mb([torch_model.memory_bank]), 2),
            "backbone_params_M": round(sum(p.numel() for p in backbone_params) / 1e6, 2),
            "backbone_MB": round(tensor_mb(backbone_params), 2),
            "state_dict_MB": round(state_dict_mb(torch_model), 2),
        },
        "latency_ms": {
            "mps": latency_ms(torch_model, "mps") if torch.backends.mps.is_available() else None,
            "cpu_1thread": latency_ms(torch_model, "cpu", threads=1, reps=10),
        },
        "fit_seconds": round(fit_seconds, 1),
        "note": "F1·오인식률 임계값은 테스트셋 기준(낙관적). 속도는 전처리 제외, 256x256 1장 중앙값",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=["resnet18", "mobilenetv3_large_100", "wide_resnet50_2"],
                        choices=list(BACKBONES))
    parser.add_argument("--ratios", nargs="+", type=float, default=RATIOS)
    parser.add_argument("--force", action="store_true", help="결과 파일이 있어도 다시 실행")
    args = parser.parse_args()

    accelerator = setup_run()
    for backbone in args.backbones:
        for ratio in args.ratios:
            out = METRICS_DIR / f"compression_patchcore_{backbone}_cs{ratio:g}_{CATEGORY}.json"
            if out.exists() and not args.force:
                print(f"[skip] {out.name} (이미 있음)")
                continue
            print(f"\n=== PatchCore {backbone}, coreset {ratio:.0%} ===", flush=True)
            result = run(backbone, ratio, accelerator)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            m, s, l, e = result["metrics"], result["size"], result["latency_ms"], result["error_rates"]
            print(f"  Image AUROC {m['image_AUROC']:.4f} / Pixel AUROC {m['pixel_AUROC']:.4f} / FPR {e['false_positive_rate']:.3f}"
                  f" / 메모리 뱅크 {s['memory_bank_MB']} MB / MPS {l['mps']} ms / CPU1 {l['cpu_1thread']} ms", flush=True)
            print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
