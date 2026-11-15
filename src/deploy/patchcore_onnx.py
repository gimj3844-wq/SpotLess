"""
SpotLess - 대시보드 탑재용 경량 PatchCore(MobileNetV3, coreset 1%) ONNX 추론·새 제품 등록

배포 폴더 deploy/patchcore_mnv3/ (git에 포함, 약 8 MB)
  - score.onnx   : 입력 (image [1,3,256,256] RGB 0~1, memory_bank [N,152]) → (pred_score [1], anomaly_map [1,1,256,256])
                   메모리 뱅크를 "입력"으로 받으므로 제품이 바뀌어도 이 파일 하나로 판정한다
  - embed.onnx   : 입력 image → 패치 특징 [1024,152]. 새 제품의 정상 사진으로 메모리 뱅크를 만들 때 쓴다
  - banks/<제품>.npy : 제품별 메모리 뱅크 (wood = 정상 247장 coreset 1%, 2529×152)
  - meta.json    : 제품별 판정 임계값·점수 표시 범위
두 ONNX 모두 ImageNet 정규화를 그래프 안에 포함한다. 수치는 11주차 양자화 실험의 ONNX FP32와 같은 계산이다.

판정 임계값
  - wood: 학습 때 anomalib이 정한 이미지 임계값(F1 최대) 31.6. 단, anomalib 기본 설정상 테스트셋으로 정해진 값이라 낙관적
  - 새 제품: 결함 사진이 없으므로 정상 사진만으로 정한다 (leave-one-out). 정상 K장 중 1장씩 빼고 나머지로 뱅크를 만들어
    뺀 사진의 점수를 재고, 그 최댓값 × THRESHOLD_MARGIN 을 임계값으로 쓴다. 정상 2장 이상 필요. --verify로 tile에서 검증

대시보드에서 쓰는 법 (torch 없이 onnxruntime·numpy·Pillow만 필요)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))         # web/app.py에서는 저장소의 src 폴더를 경로에 추가
    from deploy.patchcore_onnx import PatchCoreONNX
    pc = PatchCoreONNX()                                  # deploy/patchcore_mnv3 로드 (앱 시작 때 한 번, st.cache_resource 권장)
    r = pc.predict("사진.png", product="wood")            # {'score', 'threshold', 'is_defect', 'score_display', 'heatmap', 'ms'}
    pc.register_product("my_part", ["정상1.png", "정상2.png"])   # 새 제품 등록 (몇 초)
    r = pc.predict("새제품사진.png", product="my_part")

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/deploy/patchcore_onnx.py export   # 체크포인트 → deploy/patchcore_mnv3 (results/compression/patchcore_mnv3_cs0.01_wood.ckpt 필요)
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
THRESHOLD_MARGIN = 1.1  # 새 제품 임계값 = 정상 사진 leave-one-out 최대 점수 × 1.1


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
        self.score_sess = ort.InferenceSession(str(self.dir / "score.onnx"), opts, providers=["CPUExecutionProvider"])
        self.embed_sess = ort.InferenceSession(str(self.dir / "embed.onnx"), opts, providers=["CPUExecutionProvider"])
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.banks: dict[str, np.ndarray] = {}

    @property
    def products(self) -> list[str]:
        return list(self.meta["products"])

    def bank(self, product: str) -> np.ndarray:
        if product not in self.banks:
            self.banks[product] = np.load(self.dir / "banks" / f"{product}.npy")
        return self.banks[product]

    def score(self, x: np.ndarray, bank: np.ndarray) -> tuple[float, np.ndarray]:
        s, m = self.score_sess.run(None, {"image": x, "memory_bank": bank})
        return float(s.reshape(-1)[0]), m.reshape(SIZE, SIZE)

    def predict(self, image, product: str = "wood") -> dict:
        info = self.meta["products"][product]
        x = load_image(image)
        start = time.perf_counter()
        score, amap = self.score(x, self.bank(product))
        ms = (time.perf_counter() - start) * 1000
        thr, lo, hi = info["threshold"], info["display_min"], info["display_max"]
        # 표시용 0~1 값: 임계값이 0.5에 오도록 (anomalib 정규화와 같은 방식)
        to_display = lambda v: np.clip((v - thr) / (hi - lo) + 0.5, 0, 1)  # noqa: E731
        return {"score": score, "threshold": thr, "is_defect": score > thr,
                "score_display": float(to_display(score)), "heatmap": to_display(amap).astype(np.float32),
                "ms": round(ms, 1)}

    def embed(self, image) -> np.ndarray:
        return self.embed_sess.run(None, {"image": load_image(image)})[0]

    def register_product(self, name: str, normal_images: list, margin: float = THRESHOLD_MARGIN) -> dict:
        """정상 사진 K장(2장 이상)으로 메모리 뱅크와 임계값을 만들어 저장한다. 재학습 없음."""
        if len(normal_images) < 2:
            raise ValueError("새 제품 등록에는 정상 사진이 2장 이상 필요합니다 (임계값을 정하려면 1장을 빼고 비교해야 함)")
        embs = [self.embed(img) for img in normal_images]
        loo = []  # 1장씩 빼고 나머지로 만든 뱅크에서 뺀 사진의 점수 = 정상 사진이 받을 수 있는 점수의 추정
        for i, img in enumerate(normal_images):
            rest = np.concatenate([e for j, e in enumerate(embs) if j != i])
            loo.append(self.score(load_image(img), rest)[0])
        bank = np.concatenate(embs).astype(np.float32)
        threshold = max(loo) * margin
        (self.dir / "banks").mkdir(exist_ok=True)
        np.save(self.dir / "banks" / f"{name}.npy", bank)
        self.banks[name] = bank
        self.meta["products"][name] = {
            "threshold": threshold, "display_min": 0.0, "display_max": 2 * threshold,
            "source": f"정상 {len(normal_images)}장, 임계값 = leave-one-out 최대 점수 × {margin}",
            "normal_images": len(normal_images), "memory_bank_rows": int(bank.shape[0]),
        }
        (self.dir / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2))
        return self.meta["products"][name]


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
    (DEPLOY_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    for f in sorted(DEPLOY_DIR.rglob("*.*")):
        print(f"[saved] {f.relative_to(PROJECT_ROOT)} ({f.stat().st_size / 2**20:.2f} MB)")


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
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[saved] {path}")


if __name__ == "__main__":
    {"export": export, "verify": verify}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
