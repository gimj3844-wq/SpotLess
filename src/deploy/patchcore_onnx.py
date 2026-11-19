"""
SpotLess - 대시보드 탑재용 경량 PatchCore(MobileNetV3, coreset 1%) ONNX 추론·새 제품 등록

배포 폴더 deploy/patchcore_mnv3/ (git에 포함, 약 8 MB)
  - score.onnx   : 입력 (image [1,3,256,256] RGB 0~1, memory_bank [N,152]) → (pred_score [1], anomaly_map [1,1,256,256])
                   메모리 뱅크를 "입력"으로 받으므로 제품이 바뀌어도 이 파일 하나로 판정한다
  - score_int8.onnx : score.onnx의 백본(특징 추출)만 INT8로 바꾼 것 (ONNX Runtime 채널별 정적 양자화, 정상 학습 이미지로 보정).
                   실행 형식 전환용. 메모리 뱅크는 FP32 그대로 같이 쓴다 (11주차 양자화 실험의 "ONNX INT8 백본만"과 같은 방식)
  - embed.onnx   : 입력 image → 패치 특징 [1024,152]. 새 제품의 정상 사진으로 메모리 뱅크를 만들 때 쓴다
  - banks/<제품>.npy : 제품별 메모리 뱅크 (wood = 정상 247장 coreset 1%, 2529×152)
  - meta.json    : 제품별 판정 임계값·점수 표시 범위
두 ONNX 모두 ImageNet 정규화를 그래프 안에 포함한다. 수치는 11주차 양자화 실험의 ONNX FP32와 같은 계산이다.

판정 임계값
  - wood: 학습 때 anomalib이 정한 이미지 임계값(F1 최대) 31.6. 단, anomalib 기본 설정상 테스트셋으로 정해진 값이라 낙관적
  - 새 제품: 결함 사진이 없으므로 정상 사진만으로 정한다 (leave-one-out). 정상 K장 중 1장씩 빼고 나머지로 뱅크를 만들어
    뺀 사진의 점수를 재고, 그 최댓값(loo_max) × 여유 계수를 임계값으로 쓴다. 정상 2장 이상 필요
  - 여유 계수 기본값 1.2: verify_threshold.py(12주차) 결과 tile에 맞는 계수(1.05)가 wood에서는 정상의 31%를 결함으로 판정해,
    두 카테고리 모두 균형 정확도 0.93 이상인 보수적 값으로 정함 (wood 결과까지 보고 정한 값). 제품마다 맞지 않을 수 있어
    대시보드에서는 set_margin / predict(threshold=...)로 조정할 수 있게 한다

대시보드에서 쓰는 법 (torch 없이 onnxruntime·numpy·Pillow만 필요)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))         # web/app.py에서는 저장소의 src 폴더를 경로에 추가
    from deploy.patchcore_onnx import PatchCoreONNX
    pc = PatchCoreONNX()                                  # deploy/patchcore_mnv3 로드 (앱 시작 때 한 번, st.cache_resource 권장)
    r = pc.predict("사진.png", product="wood")            # {'score', 'threshold', 'is_defect', 'score_display', 'heatmap', 'ms', 'format'}
    r = pc.predict("사진.png", product="wood", fmt="int8")  # 실행 형식 전환 (fp32 / int8)
    pc.register_product("my_part", ["정상1.png", "정상2.png"], persist=False)  # 새 제품 등록 (0.2초, 메모리에만)
    r = pc.predict("새제품사진.png", product="my_part")
    pc.set_margin("my_part", 1.3)                          # 임계값 슬라이더: 재등록 없이 여유 계수만 바꿈
    r = pc.predict("새제품사진.png", product="my_part", threshold=40.0)  # 또는 임계값을 직접 지정 (미리보기용, 저장 안 함)
    pc.formats                                             # 실행 형식별 파일 크기 등 정보

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/deploy/patchcore_onnx.py export   # 체크포인트 → deploy/patchcore_mnv3 (results/compression/patchcore_mnv3_cs0.01_wood.ckpt 필요)
    python src/deploy/patchcore_onnx.py export_int8  # score_int8.onnx 생성 + 형식별 정확도·속도를 meta.json에 기록
    python src/deploy/patchcore_onnx.py verify   # wood 정확도, tile 정상 2장 등록 후 정확도·오판정률 확인
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
DEPLOY_DIR = PROJECT_ROOT / "deploy" / "patchcore_mnv3"
CKPT = PROJECT_ROOT / "results" / "compression" / "patchcore_mnv3_cs0.01_wood.ckpt"
SIZE = 256
THRESHOLD_MARGIN = 1.2  # 새 제품 임계값 = 정상 사진 leave-one-out 최대 점수 × 1.2 (verify_threshold.py 결과로 1.1 → 1.2)
BACKBONE = "/pc/feature_extractor/"  # score.onnx 그래프에서 백본 연산 이름 (INT8 대상)


# ---------------------------------------------------------------------------
# 실행 (대시보드용, torch 불필요)
# ---------------------------------------------------------------------------
def load_image(image) -> np.ndarray:
    """경로·PIL 이미지 → [1,3,256,256] float32 RGB 0~1."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


class PatchCoreONNX:
    def __init__(self, deploy_dir: Path = DEPLOY_DIR, threads: int | None = None) -> None:
        import onnxruntime as ort

        self.dir = Path(deploy_dir)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.sessions = {"fp32": ort.InferenceSession(str(self.dir / "score.onnx"), opts, providers=["CPUExecutionProvider"])}
        if (self.dir / "score_int8.onnx").exists():
            self.sessions["int8"] = ort.InferenceSession(str(self.dir / "score_int8.onnx"), opts,
                                                         providers=["CPUExecutionProvider"])
        self.embed_sess = ort.InferenceSession(str(self.dir / "embed.onnx"), opts, providers=["CPUExecutionProvider"])
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.banks: dict[str, np.ndarray] = {}

    @property
    def products(self) -> list[str]:
        return list(self.meta["products"])

    @property
    def formats(self) -> dict[str, dict]:
        """실행 형식별 정보 (대시보드 표시용). 측정 기록은 11주차 양자화 실험 값."""
        info = {"fp32": {"file": "score.onnx", "label": "ONNX FP32"}, "int8": {"file": "score_int8.onnx", "label": "ONNX INT8 (백본)"}}
        for k, v in info.items():
            v["available"] = k in self.sessions
            v["size_MB"] = round(((self.dir / v["file"]).stat().st_size) / 2**20, 2) if v["available"] else None
            v.update(self.meta.get("formats", {}).get(k, {}))
        return info

    def bank(self, product: str) -> np.ndarray:
        if product not in self.banks:
            self.banks[product] = np.load(self.dir / "banks" / f"{product}.npy")
        return self.banks[product]

    def threshold(self, product: str, fmt: str = "fp32") -> float:
        """형식별 임계값. INT8은 점수가 조금 높게 나와서(wood 정상 기준 약 1.1배) 따로 둔다."""
        info = self.meta["products"][product]
        return info.get(f"threshold_{fmt}", info["threshold"]) if fmt != "fp32" else info["threshold"]

    def score(self, x: np.ndarray, bank: np.ndarray, fmt: str = "fp32") -> tuple[float, np.ndarray]:
        s, m = self.sessions[fmt].run(None, {"image": x, "memory_bank": bank})
        return float(s.reshape(-1)[0]), m.reshape(SIZE, SIZE)

    def predict(self, image, product: str = "wood", fmt: str = "fp32", threshold: float | None = None) -> dict:
        """threshold를 주면 저장된 임계값 대신 그 값으로 판정 (슬라이더 미리보기용, 저장하지 않음)."""
        info = self.meta["products"][product]
        x = load_image(image)
        start = time.perf_counter()
        score, amap = self.score(x, self.bank(product), fmt)
        ms = (time.perf_counter() - start) * 1000
        thr = self.threshold(product, fmt) if threshold is None else float(threshold)
        lo, hi = info["display_min"], info["display_max"]
        # 표시용 0~1 값: 임계값이 0.5에 오도록 (anomalib 정규화와 같은 방식)
        to_display = lambda v: np.clip((v - thr) / (hi - lo) + 0.5, 0, 1)  # noqa: E731
        return {"score": score, "threshold": thr, "is_defect": score > thr,
                "score_display": float(to_display(score)), "heatmap": to_display(amap).astype(np.float32),
                "ms": round(ms, 1), "format": fmt}

    def embed(self, image) -> np.ndarray:
        return self.embed_sess.run(None, {"image": load_image(image)})[0]

    def register_product(self, name: str, normal_images: list, margin: float = THRESHOLD_MARGIN,
                         persist: bool = True) -> dict:
        """정상 사진 K장(2장 이상)으로 메모리 뱅크와 임계값을 만든다. 재학습 없음.
        persist=False면 파일에 쓰지 않고 이 객체의 메모리에만 둔다 (시연 중 저장소가 바뀌지 않게)."""
        if len(normal_images) < 2:
            raise ValueError("새 제품 등록에는 정상 사진이 2장 이상 필요합니다 (임계값을 정하려면 1장을 빼고 비교해야 함)")
        embs = [self.embed(img) for img in normal_images]
        loo = {fmt: [] for fmt in self.sessions}  # 1장씩 빼고 나머지로 만든 뱅크에서 뺀 사진의 점수 (형식별)
        for i, img in enumerate(normal_images):
            rest = np.concatenate([e for j, e in enumerate(embs) if j != i])
            x = load_image(img)
            for fmt in self.sessions:
                loo[fmt].append(self.score(x, rest, fmt)[0])
        bank = np.concatenate(embs).astype(np.float32)
        loo_max = max(loo["fp32"])
        self.banks[name] = bank
        self.meta["products"][name] = {
            "threshold": loo_max * margin, "display_min": 0.0, "display_max": 2 * loo_max * margin,
            **{f"threshold_{f}": max(v) * margin for f, v in loo.items() if f != "fp32"},
            "loo_max": loo_max, **{f"loo_max_{f}": max(v) for f, v in loo.items() if f != "fp32"},
            "loo_scores": [round(v, 3) for v in loo["fp32"]], "margin": margin,
            "source": f"정상 {len(normal_images)}장, 임계값 = leave-one-out 최대 점수 × 여유 계수",
            "normal_images": len(normal_images), "memory_bank_rows": int(bank.shape[0]), "persisted": persist,
        }
        if persist:
            (self.dir / "banks").mkdir(exist_ok=True)
            np.save(self.dir / "banks" / f"{name}.npy", bank)
            self._save_meta()
        return self.meta["products"][name]

    def set_margin(self, name: str, margin: float) -> float:
        """등록한 제품의 여유 계수만 바꿔 임계값을 다시 정한다 (재등록 없음). 새 임계값을 돌려준다.
        표시 범위(display_*)는 등록 때 값 그대로 두어, 슬라이더를 움직여도 히트맵 색 기준이 흔들리지 않게 한다."""
        info = self.meta["products"][name]
        if "loo_max" not in info:
            raise ValueError(f"{name}은 정상 사진 등록으로 만든 제품이 아니라 여유 계수가 없습니다 (predict의 threshold로 조정)")
        info["margin"], info["threshold"] = margin, info["loo_max"] * margin
        for key in [k for k in info if k.startswith("loo_max_")]:
            info["threshold_" + key.removeprefix("loo_max_")] = info[key] * margin
        if info.get("persisted"):
            self._save_meta()
        return info["threshold"]

    def _save_meta(self) -> None:
        saved = {**self.meta, "products": {k: v for k, v in self.meta["products"].items() if v.get("persisted", True)}}
        (self.dir / "meta.json").write_text(
            json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# 내보내기 (torch·anomalib 필요, 한 번만)
# ---------------------------------------------------------------------------
def export() -> None:
    import torch
    from anomalib.models import Patchcore
    from torch import nn

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    lit = Patchcore.load_from_checkpoint(str(CKPT), map_location="cpu", weights_only=False).eval()
    pc = lit.model.eval()
    wood_bank = pc.memory_bank.clone()

    class Score(nn.Module):
        """anomalib PatchcoreModel.forward 그대로, 메모리 뱅크만 입력으로 바꿔 끼운다."""

        def __init__(self) -> None:
            super().__init__()
            self.pc = pc
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, image, memory_bank):
            self.pc.memory_bank = memory_bank  # trace가 입력에서 온 텐서로 기록 → ONNX 입력이 됨
            out = self.pc((image - self.mean) / self.std)
            return out.pred_score.reshape(1), out.anomaly_map.reshape(1, 1, SIZE, SIZE)

    class Embed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pc = pc
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, image):
            feats = self.pc.feature_extractor((image - self.mean) / self.std)
            feats = {k: self.pc.feature_pooler(v) for k, v in feats.items()}
            return self.pc.reshape_embedding(self.pc.generate_embedding(feats))

    DEPLOY_DIR.joinpath("banks").mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 3, SIZE, SIZE)
    with torch.no_grad():
        torch.onnx.export(Score().eval(), (x, wood_bank), str(DEPLOY_DIR / "score.onnx"), opset_version=17,
                          input_names=["image", "memory_bank"], output_names=["pred_score", "anomaly_map"],
                          dynamic_axes={"memory_bank": {0: "bank_rows"}}, dynamo=False)
        pc.memory_bank = wood_bank
        torch.onnx.export(Embed().eval(), x, str(DEPLOY_DIR / "embed.onnx"), opset_version=17,
                          input_names=["image"], output_names=["embedding"], dynamo=False)
    np.save(DEPLOY_DIR / "banks" / "wood.npy", wood_bank.numpy().astype(np.float32))
    post = lit.post_processor
    meta = {
        "model": "PatchCore MobileNetV3-Large (blocks.2·blocks.4), coreset 1%, num_neighbors 9",
        "input": "RGB 256×256, 0~1 (ImageNet 정규화는 그래프 안에 포함)",
        "source_checkpoint": str(CKPT.relative_to(PROJECT_ROOT)),
        "products": {"wood": {
            "threshold": float(post._image_threshold), "display_min": float(post.image_min),
            "display_max": float(post.image_max),
            "source": "정상 247장 coreset 1%, 임계값 = anomalib F1 최대 임계값 (테스트셋 기준이라 낙관적)",
            "memory_bank_rows": int(wood_bank.shape[0]),
        }},
    }
    (DEPLOY_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for f in sorted(DEPLOY_DIR.rglob("*.*")):
        print(f"[saved] {f.relative_to(PROJECT_ROOT)} ({f.stat().st_size / 2**20:.2f} MB)")


def export_int8() -> None:
    """score.onnx의 백본만 INT8로 → score_int8.onnx. 보정은 wood 정상 학습 이미지만(테스트셋 사용 안 함).
    두 형식의 wood 정확도·CPU 1스레드 속도를 재서 meta.json의 formats에 기록한다 (대시보드 표시용)."""
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    bank = np.load(DEPLOY_DIR / "banks" / "wood.npy")
    train = sorted((PROJECT_ROOT / "data" / "MVTec" / "wood" / "train" / "good").glob("*.png"))

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it = iter(train)

        def get_next(self):
            path = next(self.it, None)
            return None if path is None else {"image": load_image(path), "memory_bank": bank}

    pre = DEPLOY_DIR / "score_pre.onnx"
    quant_pre_process(str(DEPLOY_DIR / "score.onnx"), str(pre), skip_symbolic_shape=True)
    nodes = [n.name for n in onnx.load(str(pre)).graph.node if BACKBONE in n.name]
    quantize_static(str(pre), str(DEPLOY_DIR / "score_int8.onnx"), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
                    nodes_to_quantize=nodes)
    pre.unlink(missing_ok=True)
    print(f"[saved] deploy/patchcore_mnv3/score_int8.onnx (백본 연산 {len(nodes)}개 INT8, 보정 정상 {len(train)}장)")

    import torch
    from torchmetrics.functional.classification import binary_auroc

    tests = _test_set("wood")
    labels = torch.tensor([int(t[1]) for t in tests])
    masks = torch.from_numpy(np.stack([_load_mask(t[2]) for t in tests]))
    meta = json.loads((DEPLOY_DIR / "meta.json").read_text(encoding="utf-8"))
    pc, pc1 = PatchCoreONNX(), PatchCoreONNX(threads=1)
    x0 = load_image(tests[0][0])
    norm = lambda t: (t - t.min()) / (t.max() - t.min() + 1e-12)  # noqa: E731
    meta["formats"] = {}
    for fmt in ["fp32", "int8"]:
        res = [pc.score(load_image(t[0]), bank, fmt) for t in tests]
        scores = torch.tensor([r[0] for r in res])
        maps = torch.from_numpy(np.stack([r[1] for r in res]))
        for _ in range(3):
            pc1.score(x0, bank, fmt)
        t = []
        for _ in range(20):
            start = time.perf_counter(); pc1.score(x0, bank, fmt); t.append((time.perf_counter() - start) * 1000)
        meta["formats"][fmt] = {
            "wood_image_AUROC": round(float(binary_auroc(norm(scores), labels)), 4),
            "wood_pixel_AUROC": round(float(binary_auroc(norm(maps).flatten(), masks.flatten())), 4),
            "cpu_1thread_ms": round(float(np.median(t)), 1),
            "measured_on": "MacBook Air (Apple Silicon) CPU 1스레드, 1장 중앙값",
        }
        print(f"  {fmt}: {meta['formats'][fmt]}")
    # wood INT8 임계값: 정상 학습 이미지에서 INT8/FP32 점수 비율(중앙값)로 FP32 임계값을 환산 (테스트셋 안 씀)
    ratio = float(np.median([pc.score(load_image(p), bank, "int8")[0] / pc.score(load_image(p), bank, "fp32")[0]
                             for p in train]))
    wood = meta["products"]["wood"]
    wood["int8_score_ratio"] = round(ratio, 4)
    wood["threshold_int8"] = wood["threshold"] * ratio
    print(f"  wood INT8 임계값 = {wood['threshold']:.2f} × {ratio:.3f} (정상 학습 {len(train)}장 점수 비율) = {wood['threshold_int8']:.2f}")
    meta["formats"]["reference"] = {
        "pytorch_fp32_cpu_1thread_ms": 105.1, "pytorch_fp32_size_MB": 13.02, "server_gpu_mps_ms": 20.2,
        "source": "11주차 quantization_patchcore_mnv3_wood.json, benchmark(compression_patchcore_mobilenetv3_large_100_cs0.01_wood.json)",
    }
    (DEPLOY_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[saved] deploy/patchcore_mnv3/meta.json (formats)")


def _test_set(category: str) -> list:
    root = PROJECT_ROOT / "data" / "MVTec" / category
    items = []
    for d in sorted((root / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            items.append((p, d.name != "good", root / "ground_truth" / d.name / f"{p.stem}_mask.png" if d.name != "good" else None))
    return items


def _load_mask(mask) -> np.ndarray:
    if mask is None:
        return np.zeros((SIZE, SIZE), np.int64)
    return (np.asarray(Image.open(mask).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 0).astype(np.int64)


# ---------------------------------------------------------------------------
# 검증: wood 정확도가 양자화 실험 ONNX FP32와 같은지, tile 정상 2장 등록이 few-shot 실험과 같은지
# ---------------------------------------------------------------------------
def verify() -> None:
    import shutil
    import tempfile

    import torch
    from torchmetrics.functional.classification import binary_auroc

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from metalearning.data import sample_support_indices

    data_root = PROJECT_ROOT / "data" / "MVTec"

    def test_set(category: str):
        items = []
        for d in sorted((data_root / category / "test").iterdir()):
            for p in sorted(d.glob("*.png")):
                mask = data_root / category / "ground_truth" / d.name / f"{p.stem}_mask.png"
                items.append((p, d.name != "good", mask if d.name != "good" else None))
        return items

    def run(pc: PatchCoreONNX, category: str, product: str) -> dict:
        scores, labels, maps, masks, preds, times = [], [], [], [], [], []
        for p, is_defect, mask in test_set(category):
            r = pc.predict(p, product)
            scores.append(r["score"]); labels.append(int(is_defect)); preds.append(r["is_defect"]); times.append(r["ms"])
            maps.append(torch.from_numpy(r["heatmap"]))
            m = np.zeros((SIZE, SIZE), np.int64) if mask is None else \
                (np.asarray(Image.open(mask).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 0).astype(np.int64)
            masks.append(torch.from_numpy(m))
        s, y, pr = torch.tensor(scores), torch.tensor(labels), np.array(preds)
        norm = lambda t: (t - t.min()) / (t.max() - t.min() + 1e-12)  # noqa: E731
        ly = np.array(labels, bool)
        return {"image_AUROC": round(float(binary_auroc(norm(s), y)), 4),
                "pixel_AUROC": round(float(binary_auroc(norm(torch.stack(maps)).flatten(), torch.stack(masks).flatten())), 4),
                "FPR": round(float((pr & ~ly).sum() / (~ly).sum()), 3), "FNR": round(float((~pr & ly).sum() / ly.sum()), 3),
                "median_ms_all_threads": float(np.median(times)), "test_images": len(labels)}

    tmp = Path(tempfile.mkdtemp(prefix="pc_deploy_"))
    try:
        shutil.copytree(DEPLOY_DIR, tmp / "d")  # 검증용 등록이 배포 폴더를 바꾸지 않도록 복사본에서
        pc = PatchCoreONNX(tmp / "d")
        out = {"wood": run(pc, "wood", "wood")}
        train = sorted((data_root / "tile" / "train" / "good").glob("*.png"))
        for k in [2, 4]:
            names = [train[i] for i in sample_support_indices(len(train), k, 0)]  # few-shot 실험 seed 0과 같은 사진
            info = pc.register_product(f"tile_k{k}", names)
            out[f"tile_k{k}"] = {**run(pc, "tile", f"tile_k{k}"), "support": [p.name for p in names],
                                 "threshold": round(info["threshold"], 2)}
        pc1 = PatchCoreONNX(tmp / "d", threads=1)
        x = load_image(test_set("wood")[0][0])
        for _ in range(3):
            pc1.score(x, pc1.bank("wood"))
        t = []
        for _ in range(20):
            start = time.perf_counter(); pc1.score(x, pc1.bank("wood")); t.append((time.perf_counter() - start) * 1000)
        out["wood"]["cpu_1thread_ms"] = round(float(np.median(t)), 1)
        reg = []
        for _ in range(3):
            start = time.perf_counter(); pc1.register_product("timing", names[:2]); reg.append(time.perf_counter() - start)
        out["register_2_images_seconds_1thread"] = round(float(np.median(reg)), 2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    path = PROJECT_ROOT / "outputs" / "metrics" / "deploy_patchcore_mnv3_verify.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[saved] {path}")


if __name__ == "__main__":
    {"export": export, "export_int8": export_int8, "verify": verify}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
