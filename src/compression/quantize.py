"""
SpotLess - 경량화 3단계: 사후 양자화(PTQ, FP32 → INT8) 전후 비교 (11주차)

대상: 대시보드 탑재 후보 2개 (wood)
  - patchcore_mnv3 : PatchCore MobileNetV3-Large, coreset 1% (경량화 1단계 최적 조합). 체크포인트가 없으면 한 번 만들어 저장
                     (results/compression/patchcore_mnv3_cs0.01_wood.ckpt, MPS 약 5분)
  - fastflow       : 기존 wood 체크포인트 results/Fastflow/MVTecAD/wood/latest

비교하는 형식 (모두 같은 그래프: ImageNet 정규화 → 모델 본체 → 원점수·히트맵)
  - pytorch_fp32   : 기준
  - onnx_fp32      : ONNX Runtime
  - onnx_int8      : ONNX Runtime 정적 양자화 (QDQ, 가중치·활성화 INT8, 그래프 전체)
  - openvino_fp32  : OpenVINO
  - openvino_int8  : OpenVINO + NNCF 사후 양자화 (그래프 전체)
  - *_int8_backbone: 백본(특징 추출, /model/feature_extractor/)만 INT8, 나머지(flow·거리 계산·히트맵)는 FP32
                     → FastFlow는 전체 INT8에서 점수가 무너져(AUROC 약 0.5) 혼합 정밀도를 따로 잰다

설계상 주의
  - anomalib의 export(INT8_PTQ)는 보정(calibration)에 val 로더 = 테스트셋(결함 포함)을 쓴다. 테스트 누수를 피하려고
    여기서는 **정상 학습 이미지만**으로 보정한다 (wood train/good 247장, 증강 없음).
  - anomalib 내보내기 그래프에는 점수를 0~1로 자르는 후처리가 붙어 AUROC가 왜곡될 수 있어, 원점수를 내는 그래프를 직접 만든다.
  - 정확도는 256×256에서 계산 (정답 마스크는 최근접 보간으로 축소). 그래서 기존 JSON 값과 조금 다를 수 있고,
    같은 표 안의 형식끼리만 비교한다. 점수는 min-max 정규화 후 AUROC (torchmetrics의 sigmoid 처리 회피).
  - 속도: CPU 1스레드(저사양 기기 근사), 256×256 1장, 워밍업 3회 후 20회 중앙값. 정규화 포함, 이미지 읽기·리사이즈 제외.
  - 크기: 저장된 파일 크기 (PyTorch는 state_dict, ONNX는 .onnx, OpenVINO는 .xml + .bin).
  - Apple Silicon(ARM) CPU에서 잰 값이다. INT8 연산 가속은 CPU 명령어 지원에 따라 달라서, x86 서버·PC와 속도 비율이 다를 수 있다.

결과: outputs/metrics/quantization_<모델>_wood.json, 변환 파일은 results/compression/quantized/<모델>/

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/compression/quantize.py                       # 두 모델 모두
    python src/compression/quantize.py --models fastflow     # 하나만
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.functional.classification import binary_auroc

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomalib.data import MVTecAD  # noqa: E402
from anomalib.engine import Engine  # noqa: E402
from anomalib.models import Fastflow, Patchcore  # noqa: E402

from models.common import METRICS_DIR, RESULTS_ROOT, setup_run  # noqa: E402
from preprocessing.augment import get_wood_datamodule  # noqa: E402

SIZE = 256
BACKBONE = "/model/feature_extractor/"  # ONNX·OpenVINO 그래프에서 백본 연산 이름에 들어 있는 경로
# ONNX Runtime 가중치 양자화 단위. 채널별이 정확하지만(PatchCore 백본 INT8 Pixel 0.748 → 0.944),
# onnxruntime 1.31의 채널별 양자화는 FastFlow LayerNorm bias에서 shape 오류가 나서 FastFlow만 텐서 단위로 둔다
PER_CHANNEL = {"patchcore_mnv3": True, "fastflow": False}
OUT_ROOT = RESULTS_ROOT / "compression" / "quantized"
MNV3_CKPT = RESULTS_ROOT / "compression" / "patchcore_mnv3_cs0.01_wood.ckpt"
FASTFLOW_CKPT = RESULTS_ROOT / "Fastflow" / "MVTecAD" / "wood" / "latest" / "weights" / "lightning" / "model.ckpt"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class RawScoreModel(nn.Module):
    """[0,1] RGB 256×256 → (이미지 점수, 히트맵). 정규화만 포함하고 anomalib 후처리(0~1 자르기)는 뺀다."""

    def __init__(self, torch_model: nn.Module) -> None:
        super().__init__()
        self.model = torch_model.eval()
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model((image - self.mean) / self.std)
        return out.pred_score.reshape(-1), out.anomaly_map.reshape(image.shape[0], 1, SIZE, SIZE)


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load_split(split: str) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """wood 이미지(증강 없음)를 256×256 [0,1]로. test면 라벨·마스크도."""
    dm = MVTecAD(root=str(PROJECT_ROOT / "data" / "MVTec"), category="wood", train_batch_size=16, eval_batch_size=16,
                 num_workers=0, train_augmentations=None, val_augmentations=None, test_augmentations=None)
    dm.setup()
    loader = dm.train_dataloader() if split == "train" else dm.test_dataloader()
    images, labels, masks = [], [], []
    for batch in loader:
        images.append(F.interpolate(batch.image, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False))
        if split == "test":
            labels.append(batch.gt_label.int())
            masks.append(F.interpolate(batch.gt_mask.float().unsqueeze(1), size=(SIZE, SIZE), mode="nearest").int())
    images = torch.cat(images).clamp(0, 1)
    if split == "train":
        return images, None, None
    return images, torch.cat(labels), torch.cat(masks)


# ---------------------------------------------------------------------------
# 모델 준비
# ---------------------------------------------------------------------------
def load_torch_model(name: str) -> nn.Module:
    if name == "fastflow":
        return Fastflow.load_from_checkpoint(str(FASTFLOW_CKPT), map_location="cpu", weights_only=False).model
    if not MNV3_CKPT.exists():
        print(f"[patchcore_mnv3] 체크포인트가 없어 새로 만듭니다 → {MNV3_CKPT}")
        accelerator = setup_run()
        model = Patchcore(backbone="mobilenetv3_large_100", layers=("blocks.2", "blocks.4"), pre_trained=True,
                          coreset_sampling_ratio=0.01, num_neighbors=9, visualizer=False)
        engine = Engine(default_root_dir=RESULTS_ROOT / "compression" / "tmp", accelerator=accelerator, devices=1,
                        logger=False)
        engine.fit(model=model, datamodule=get_wood_datamodule())
        MNV3_CKPT.parent.mkdir(parents=True, exist_ok=True)
        engine.trainer.save_checkpoint(str(MNV3_CKPT))
    return Patchcore.load_from_checkpoint(str(MNV3_CKPT), map_location="cpu", weights_only=False).model


# ---------------------------------------------------------------------------
# 변환·양자화
# ---------------------------------------------------------------------------
def export_all(name: str, wrapper: RawScoreModel, calib: torch.Tensor) -> dict[str, Path]:
    import nncf
    import openvino as ov
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    paths = {"pytorch_fp32": out / "model_fp32.pt", "onnx_fp32": out / "model_fp32.onnx",
             "onnx_int8": out / "model_int8.onnx", "onnx_int8_backbone": out / "model_int8_backbone.onnx",
             "openvino_fp32": out / "model_fp32.xml", "openvino_int8": out / "model_int8.xml",
             "openvino_int8_backbone": out / "model_int8_backbone.xml"}
    torch.save(wrapper.state_dict(), paths["pytorch_fp32"])
    dummy = calib[:1]
    torch.onnx.export(wrapper, dummy, str(paths["onnx_fp32"]), input_names=["image"],
                      output_names=["pred_score", "anomaly_map"], opset_version=17, dynamo=False)

    # ONNX Runtime 정적 양자화 (정상 학습 이미지로 보정)
    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it = iter(calib[i : i + 1].numpy() for i in range(len(calib)))

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"image": x}

    import onnx

    pre = out / "model_fp32_pre.onnx"
    quant_pre_process(str(paths["onnx_fp32"]), str(pre), skip_symbolic_shape=True)
    backbone_nodes = [n.name for n in onnx.load(str(pre)).graph.node if BACKBONE in n.name]
    for key, nodes in [("onnx_int8", None), ("onnx_int8_backbone", backbone_nodes)]:
        quantize_static(str(pre), str(paths[key]), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=PER_CHANNEL[name], nodes_to_quantize=nodes)
    pre.unlink(missing_ok=True)

    # OpenVINO FP32 → NNCF INT8 (같은 보정 이미지)
    ov_model = ov.convert_model(str(paths["onnx_fp32"]))
    ov.save_model(ov_model, str(paths["openvino_fp32"]), compress_to_fp16=False)
    dataset = nncf.Dataset([calib[i : i + 1].numpy() for i in range(len(calib))])
    q_model = nncf.quantize(ov_model, dataset, subset_size=len(calib))
    ov.save_model(q_model, str(paths["openvino_int8"]), compress_to_fp16=False)
    keep_fp32 = nncf.IgnoredScope(patterns=[f"^(?!.*{BACKBONE}).*$"], validate=False)  # 백본이 아닌 연산은 모두 제외
    q_model = nncf.quantize(ov.convert_model(str(paths["onnx_fp32"])), dataset, subset_size=len(calib),
                            ignored_scope=keep_fp32)
    ov.save_model(q_model, str(paths["openvino_int8_backbone"]), compress_to_fp16=False)
    return paths


def file_mb(path: Path) -> float:
    files = [path, path.with_suffix(".bin")] if path.suffix == ".xml" else [path]
    return round(sum(p.stat().st_size for p in files if p.exists()) / 2**20, 2)


def make_runner(kind: str, path: Path, wrapper: RawScoreModel, threads: int | None):
    """1장(1,3,256,256) numpy → (점수, 히트맵) numpy 를 돌려주는 함수."""
    if kind == "pytorch_fp32":
        def run(x):
            with torch.no_grad():
                s, m = wrapper(torch.from_numpy(x))
            return s.numpy(), m.numpy()
        return run
    if kind.startswith("onnx"):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return lambda x: tuple(sess.run(None, {"image": x}))
    import openvino as ov
    config = {"PERFORMANCE_HINT": "LATENCY"}
    if threads:
        config["INFERENCE_NUM_THREADS"] = threads
    compiled = ov.Core().compile_model(str(path), "CPU", config)
    return lambda x: tuple(compiled(x).values())


def evaluate(run, images: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor) -> dict:
    scores, maps = [], []
    for i in range(len(images)):
        s, m = run(images[i : i + 1].numpy())
        scores.append(float(np.asarray(s).reshape(-1)[0]))
        maps.append(torch.from_numpy(np.asarray(m, dtype=np.float32)).reshape(1, SIZE, SIZE))
    scores, maps = torch.tensor(scores), torch.cat(maps)
    norm = lambda t: (t - t.min()) / (t.max() - t.min() + 1e-12)  # noqa: E731
    return {"image_AUROC": round(float(binary_auroc(norm(scores), labels)), 4),
            "pixel_AUROC": round(float(binary_auroc(norm(maps).flatten(), masks.flatten())), 4)}


def latency_ms(run, x: np.ndarray, reps: int = 20) -> float:
    for _ in range(3):
        run(x)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        run(x)
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 1)


def run_model(name: str, calib: torch.Tensor, test: tuple) -> dict:
    wrapper = RawScoreModel(load_torch_model(name)).eval()
    print(f"[{name}] ONNX·OpenVINO 변환과 INT8 양자화 (보정: 정상 학습 이미지 {len(calib)}장)")
    paths = export_all(name, wrapper, calib)
    images, labels, masks = test
    x = images[:1].numpy()
    results = {}
    for kind, path in paths.items():
        print(f"  - {kind}: 정확도·속도 측정")
        acc = evaluate(make_runner(kind, path, wrapper, threads=None), images, labels, masks)
        prev = torch.get_num_threads()
        torch.set_num_threads(1)
        lat = latency_ms(make_runner(kind, path, wrapper, threads=1), x)
        torch.set_num_threads(prev)
        results[kind] = {**acc, "cpu_1thread_ms": lat, "size_MB": file_mb(path),
                         "file": str(path.relative_to(PROJECT_ROOT))}
        print(f"    {results[kind]}")
    base = results["pytorch_fp32"]
    for r in results.values():
        r["speedup_vs_pytorch"] = round(base["cpu_1thread_ms"] / r["cpu_1thread_ms"], 2)
        r["image_AUROC_drop"] = round(base["image_AUROC"] - r["image_AUROC"], 4)
        r["pixel_AUROC_drop"] = round(base["pixel_AUROC"] - r["pixel_AUROC"], 4)
    payload = {
        "model": name, "category": "wood", "input_size": SIZE,
        "calibration": f"wood train/good {len(calib)}장 (정상만, 증강 없음)",
        "onnxruntime_weight_quant": "채널별" if PER_CHANNEL[name] else "텐서 단위",
        "test_images": int(len(labels)),
        "note": "정확도는 256×256·원점수 기준이라 기존 JSON과 조금 다를 수 있음. 속도는 Apple Silicon CPU 1스레드, 정규화 포함",
        "results": results,
    }
    path = METRICS_DIR / f"quantization_{name}_wood.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"[saved] {path}")
    return payload


def write_summary() -> Path:
    """저장된 quantization_*_wood.json을 표 하나로 (보고서·PPT·대시보드용)."""
    import csv

    path = METRICS_DIR / "quantization_summary_wood.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "format", "image_AUROC", "pixel_AUROC", "image_AUROC_drop", "pixel_AUROC_drop",
                    "cpu_1thread_ms", "speedup_vs_pytorch", "size_MB"])
        for name in ["patchcore_mnv3", "fastflow"]:
            src = METRICS_DIR / f"quantization_{name}_wood.json"
            if not src.exists():
                continue
            for kind, r in json.loads(src.read_text())["results"].items():
                w.writerow([name, kind, r["image_AUROC"], r["pixel_AUROC"], r["image_AUROC_drop"], r["pixel_AUROC_drop"],
                            r["cpu_1thread_ms"], r["speedup_vs_pytorch"], r["size_MB"]])
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=["patchcore_mnv3", "fastflow"], choices=["patchcore_mnv3", "fastflow"],
                        help="비우면(--models) 측정 없이 요약 표만 다시 만든다")
    args = parser.parse_args()
    if args.models:
        calib, _, _ = load_split("train")
        test = load_split("test")
        for name in args.models:
            run_model(name, calib, test)
    print(f"[saved] {write_summary()}")


if __name__ == "__main__":
    main()
