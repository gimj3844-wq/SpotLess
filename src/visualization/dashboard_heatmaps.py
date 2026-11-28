"""
SpotLess - 대시보드용 최종 모델 히트맵 이미지 모음

대시보드 "결함 이미지 결과 비교"에 쓰는 이미지를 최종 학습 모델 결과로 모은다.
기존 web/assets/fastflow·padim은 10/18 예비 실행(FastFlow 1에폭) 이미지이고, PatchCore·EfficientAD는 git에 없는
results/ 폴더를 읽어 다른 PC에서는 보이지 않으므로, 최종 7종을 같은 형식으로 git에 넣을 수 있는 크기만 모은다.

입력: results/<모델>/MVTecAD/wood/latest/images/<결함 유형>/<번호>.png  (anomalib 학습·평가 때 저장한 결과 이미지,
      1024×256 = 원본 | 정답 마스크 | 이상 히트맵 | 예측 마스크)
출력: web/assets/final/<모델 폴더>/wood/<결함 유형>/<번호>.png  (기존 web/assets/<모델>/wood/... 와 같은 구조)
      web/assets/final/manifest.json  (모델 표시 이름·폴더·성능 지표·출처)
      web/assets/final/README.md

기존 web/assets/fastflow·padim(김지수)은 건드리지 않는다. 대시보드에서는 이미지 경로만 web/assets/final/...로 바꾸면 된다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/visualization/dashboard_heatmaps.py
"""

import json
import shutil
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
RESULTS = PROJECT_ROOT / "results"
METRICS = PROJECT_ROOT / "outputs" / "metrics"
OUT = PROJECT_ROOT / "web" / "assets" / "final"
CATEGORY = "wood"
SAMPLES = ["000.png", "001.png"]  # 결함 유형마다 2장 (000은 보고서 그림 heatmap_models_wood.png와 같은 사진)

# (표시 이름, 출력 폴더, results 폴더, 지표 JSON, 학습 설정 설명) — 보고서 표 순서
MODELS = [
    ("FastFlow", "fastflow", "Fastflow", "fastflow_wood.json", "ResNet-18, 50에폭"),
    ("PatchCore", "patchcore", "Patchcore", "patchcore_wood.json", "WRN-50, coreset 10%"),
    ("PaDiM", "padim", "Padim", "padim_wood.json", "ResNet-18"),
    ("WinCLIP", "winclip", "WinClip", "winclip_wood.json", "제로샷, 학습 없음"),
    ("EfficientAD", "efficientad", "EfficientAd", "efficientad_wood_steps1000.json", "1,000 steps"),
    ("Reverse Distillation", "reverse_distillation", "ReverseDistillation", "reverse_distillation_wood.json", "WRN-50, 20에폭"),
    ("Autoencoder", "autoencoder", "Autoencoder", "autoencoder_wood.json", "직접 구현, 200에폭"),
]


def metrics(name: str) -> dict:
    path = METRICS / name
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data.get("metrics", data)
    return {k: round(float(m[k]), 4) for k in ("image_AUROC", "pixel_AUROC") if k in m}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    manifest = {"category": CATEGORY, "samples": SAMPLES,
                "layout": "1024×256 = 원본 | 정답 마스크 | 이상 히트맵 | 예측 마스크 (anomalib 결과 이미지)",
                "note": "히트맵 색 세기는 모델마다 정규화 기준이 달라 모델끼리 직접 비교하지 않는다", "models": []}
    total = 0
    for label, folder, src_folder, metric_file, setting in MODELS:
        src_root = (RESULTS / src_folder / "MVTecAD" / CATEGORY / "latest").resolve() / "images"
        types = sorted(p.name for p in src_root.iterdir() if p.is_dir())
        for dtype in types:
            for name in SAMPLES:
                src = src_root / dtype / name
                if not src.exists():
                    continue
                dst = OUT / folder / CATEGORY / dtype / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(src).convert("RGB").save(dst, optimize=True)
                total += 1
        manifest["models"].append({"label": label, "folder": folder, "setting": setting, "defect_types": types,
                                   "metrics": metrics(metric_file),
                                   "source": str(src_root.relative_to(PROJECT_ROOT))})
        print(f"[{label}] {src_root.relative_to(PROJECT_ROOT)} → {folder}/  {manifest['models'][-1]['metrics']}")
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*.png")) / 1e6
    print(f"[saved] {OUT.relative_to(PROJECT_ROOT)}  이미지 {total}장, {size:.1f} MB")


README = """# 대시보드용 최종 모델 히트맵 (wood)

`python src/visualization/dashboard_heatmaps.py`로 만든 폴더. 최종 학습 모델 7종의 wood 결과 이미지를
결함 유형(color·combined·hole·liquid·scratch·good)마다 2장(000·001)씩 모았다.

- 구조: `final/<모델>/wood/<결함 유형>/<번호>.png` (기존 `web/assets/fastflow/wood/...`와 같은 구조)
- 모델 폴더: fastflow, patchcore, padim, winclip, efficientad, reverse_distillation, autoencoder
- 이미지 한 장 = 원본 | 정답 마스크 | 이상 히트맵 | 예측 마스크 (1024×256)
- `manifest.json`: 모델 표시 이름, 학습 설정, wood Image·Pixel AUROC, 원본 결과 폴더
- 기존 `web/assets/fastflow`(1에폭 예비 실행)·`padim`(10/18 CPU 예비 실행)을 대신할 최종본.
  PatchCore·EfficientAD도 여기 있으므로 `results/`나 OneDrive 경로 없이 어느 PC에서나 보인다.
- 히트맵 색 세기는 모델마다 정규화 기준이 달라 모델끼리 직접 비교하지 않는다.

대시보드 연결 예시:

```python
FINAL_ASSETS = PROJECT_ROOT / "web" / "assets" / "final"
manifest = json.loads((FINAL_ASSETS / "manifest.json").read_text(encoding="utf-8"))
for m in manifest["models"]:
    image_path = FINAL_ASSETS / m["folder"] / "wood" / defect / sample_name   # defect, sample_name = 선택값
```
"""


if __name__ == "__main__":
    main()
