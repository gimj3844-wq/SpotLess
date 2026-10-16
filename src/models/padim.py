"""
SpotLess - PaDiM wood 카테고리 학습/평가

PaDiM은 PatchCore처럼 역전파 학습 없이 사전학습 백본 특징을 쓰지만, 메모리 뱅크 대신
패치 위치마다 정상 특징의 다변량 가우시안(평균·공분산)을 저장하고, 테스트 패치와의
마할라노비스 거리로 이상을 판정한다. 학습 데이터를 1회 통과하면 끝난다.

백본은 anomalib 기본값인 ResNet-18을 쓴다. WideResNet-50으로 바꾸면 위치별 공분산
행렬(특징 550차원)이 수 GB가 되어 MacBook 메모리로 감당하기 어렵다
(논문도 ResNet-18 결과를 함께 보고함).

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/padim.py
    python src/models/padim.py --ckpt <체크포인트 경로>  # 학습 없이 평가만
"""

import argparse
import sys
import time
from pathlib import Path

from anomalib.engine import Engine
from anomalib.models import Padim

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import RESULTS_ROOT, print_results, save_metrics, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

BACKBONE = "resnet18"


def get_padim_model() -> Padim:
    return Padim(
        backbone=BACKBONE,
        layers=["layer1", "layer2", "layer3"],
        pre_trained=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=None, help="지정하면 학습을 건너뛰고 평가만 한다")
    args = parser.parse_args()

    accelerator = setup_run()
    datamodule = get_wood_datamodule()
    model = get_padim_model()
    engine = Engine(default_root_dir=RESULTS_ROOT, accelerator=accelerator, devices=1)

    fit_seconds = None
    if args.ckpt is None:
        print(f"[1/2] PaDiM ({CATEGORY}) 가우시안 분포 추정 중... (accelerator={accelerator})")
        start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        fit_seconds = round(time.perf_counter() - start, 1)
    else:
        print(f"[1/2] 체크포인트 사용, 학습 생략: {args.ckpt}")

    print("[2/2] 테스트셋 평가 중...")
    start = time.perf_counter()
    test_results = engine.test(model=model, datamodule=datamodule, ckpt_path=str(args.ckpt) if args.ckpt else None)
    test_seconds = round(time.perf_counter() - start, 1)

    print_results("PaDiM", test_results)
    save_metrics(
        f"padim_{CATEGORY}.json",
        {
            "model": "Padim",
            "backbone": BACKBONE,
            "category": CATEGORY,
            "accelerator": accelerator,
            "checkpoint": str(args.ckpt) if args.ckpt else None,
            "fit_seconds": fit_seconds,
            "test_seconds": test_seconds,
        },
        test_results,
    )
    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/Padim/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()
