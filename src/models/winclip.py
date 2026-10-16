"""
SpotLess - WinCLIP wood 카테고리 제로샷 평가

WinCLIP은 사전학습된 CLIP(이미지-텍스트 모델)에 "a photo of a damaged wood" 같은
정상/이상 문장 묶음을 주고, 이미지 창(window)마다 어느 문장에 더 가까운지로 이상을 판정한다.
정상 이미지로 학습하지 않는 제로샷(k_shot=0) 방식이라 다른 모델과 성격이 다르다.
  - engine.fit은 학습 없이 검증셋으로 점수 정규화·임계값만 계산한다
  - 입력 크기는 CLIP 백본 기준 240x240 고정 (다른 모델과 다름)
  - 학습을 안 하므로 train 증강은 결과에 영향이 없다
  - 최초 실행 시 open_clip의 CLIP 가중치(ViT-B-16-plus-240)를 자동 다운로드한다
  - open-clip-torch 패키지가 필요하다 (requirements.txt에 포함)

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/winclip.py
"""

import sys
import time
from pathlib import Path

from anomalib.engine import Engine
from anomalib.models import WinClip

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import RESULTS_ROOT, print_results, save_metrics, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402


def get_winclip_model(class_name: str = CATEGORY) -> WinClip:
    """class_name은 프롬프트 문장에 들어가는 대상 이름 (예: "a photo of a flawless wood")."""
    return WinClip(class_name=class_name, k_shot=0)


def main() -> None:
    accelerator = setup_run()
    datamodule = get_wood_datamodule()
    model = get_winclip_model()
    engine = Engine(default_root_dir=RESULTS_ROOT, accelerator=accelerator, devices=1)

    print(f"[1/2] WinCLIP ({CATEGORY}) 제로샷 정규화·임계값 계산 중... (accelerator={accelerator})")
    start = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    fit_seconds = round(time.perf_counter() - start, 1)

    print("[2/2] 테스트셋 평가 중...")
    start = time.perf_counter()
    test_results = engine.test(model=model, datamodule=datamodule)
    test_seconds = round(time.perf_counter() - start, 1)

    print_results("WinCLIP", test_results)
    save_metrics(
        f"winclip_{CATEGORY}.json",
        {
            "model": "WinClip",
            "k_shot": 0,
            "class_name": CATEGORY,
            "category": CATEGORY,
            "accelerator": accelerator,
            "fit_seconds": fit_seconds,
            "test_seconds": test_seconds,
        },
        test_results,
    )
    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/WinClip/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()
