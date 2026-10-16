"""
SpotLess - FastFlow wood 카테고리 학습/평가

FastFlow는 사전학습 백본(고정) 특징을 2D normalizing flow로 표준정규분포에 맞추도록
역전파 학습한다. 테스트 시 특징이 정규분포에서 얼마나 벗어나는지(낮은 우도)로 이상을 판정한다.
  - 백본: anomalib 기본값 ResNet-18 (flow 블록만 학습)
  - anomalib에 에폭 상한이 없어(Lightning 기본 1000) --max-epochs를 반드시 지정해야 한다
  - 논문 기준 500에폭. MacBook Air(MPS) 실측 약 32초/에폭 → 500에폭이면 약 4.5시간

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/fastflow.py --max-epochs 50
    python src/models/fastflow.py --ckpt <체크포인트 경로>  # 학습 없이 평가만
"""

import argparse
import sys
import time
from pathlib import Path

from anomalib.engine import Engine
from anomalib.models import Fastflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import RESULTS_ROOT, print_results, save_metrics, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

BACKBONE = "resnet18"


def get_fastflow_model() -> Fastflow:
    return Fastflow(backbone=BACKBONE, pre_trained=True, flow_steps=8)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--max-epochs", type=int, help="학습 에폭 수 (논문 기준 500)")
    group.add_argument("--ckpt", type=Path, help="지정하면 학습을 건너뛰고 평가만 한다")
    args = parser.parse_args()

    accelerator = setup_run()
    datamodule = get_wood_datamodule()
    model = get_fastflow_model()
    # 검증은 마지막 에폭에 한 번만: 조기 종료를 안 쓰므로 중간 검증은 기록용일 뿐이고,
    # MPS에서 매 에폭 픽셀 AUROC(약 500만 픽셀 ROC)를 계산하다 간헐적으로 AcceleratorError가 났다
    engine = Engine(
        default_root_dir=RESULTS_ROOT,
        accelerator=accelerator,
        devices=1,
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=args.max_epochs or 1,
    )

    fit_seconds = None
    if args.ckpt is None:
        print(f"[1/2] FastFlow ({CATEGORY}) 학습 중... (accelerator={accelerator}, max_epochs={args.max_epochs})")
        start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        fit_seconds = round(time.perf_counter() - start, 1)
    else:
        print(f"[1/2] 체크포인트 사용, 학습 생략: {args.ckpt}")

    print("[2/2] 테스트셋 평가 중...")
    start = time.perf_counter()
    test_results = engine.test(model=model, datamodule=datamodule, ckpt_path=str(args.ckpt) if args.ckpt else None)
    test_seconds = round(time.perf_counter() - start, 1)

    print_results("FastFlow", test_results)
    save_metrics(
        f"fastflow_{CATEGORY}.json",
        {
            "model": "Fastflow",
            "backbone": BACKBONE,
            "category": CATEGORY,
            "max_epochs": args.max_epochs,
            "accelerator": accelerator,
            "checkpoint": str(args.ckpt) if args.ckpt else None,
            "fit_seconds": fit_seconds,
            "test_seconds": test_seconds,
        },
        test_results,
    )
    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/Fastflow/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()
