"""
SpotLess - Reverse Distillation wood 카테고리 학습/평가

Reverse Distillation은 사전학습 teacher(인코더, 고정)의 특징을 압축(bottleneck)한 뒤,
student(디코더)가 거꾸로 teacher의 다중 스케일 특징을 복원하도록 역전파 학습한다.
정상 패턴만 복원하도록 배웠기 때문에, 결함 부위에서 복원 오차가 커지고 그것이 히트맵이 된다.
  - teacher: WideResNet-50 (PatchCore와 같은 백본), layer1~3
  - anomalib에 에폭 상한이 없어(Lightning 기본 1000) --max-epochs를 반드시 지정해야 한다
  - 논문 기준 200에폭. MacBook Air(MPS) 실측 약 100초/에폭 → 200에폭이면 약 5.5시간

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/reverse_distillation.py --max-epochs 20
    python src/models/reverse_distillation.py --ckpt <체크포인트 경로>  # 학습 없이 평가만
"""

import argparse
import sys
import time
from pathlib import Path

from anomalib.engine import Engine
from anomalib.models import ReverseDistillation

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import RESULTS_ROOT, print_results, save_metrics, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

BACKBONE = "wide_resnet50_2"


def get_reverse_distillation_model() -> ReverseDistillation:
    return ReverseDistillation(
        backbone=BACKBONE,
        layers=("layer1", "layer2", "layer3"),
        pre_trained=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--max-epochs", type=int, help="학습 에폭 수 (논문 기준 200)")
    group.add_argument("--ckpt", type=Path, help="지정하면 학습을 건너뛰고 평가만 한다")
    args = parser.parse_args()

    accelerator = setup_run()
    datamodule = get_wood_datamodule(num_workers=0)
    model = get_reverse_distillation_model()
    engine = Engine(
        default_root_dir=RESULTS_ROOT,
        accelerator=accelerator,
        devices=1,
        max_epochs=args.max_epochs,
    )

    fit_seconds = None
    if args.ckpt is None:
        print(
            f"[1/2] Reverse Distillation ({CATEGORY}) 학습 중... "
            f"(accelerator={accelerator}, max_epochs={args.max_epochs})"
        )
        start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        fit_seconds = round(time.perf_counter() - start, 1)
    else:
        print(f"[1/2] 체크포인트 사용, 학습 생략: {args.ckpt}")

    print("[2/2] 테스트셋 평가 중...")
    start = time.perf_counter()
    test_results = engine.test(model=model, datamodule=datamodule, ckpt_path=str(args.ckpt) if args.ckpt else None)
    test_seconds = round(time.perf_counter() - start, 1)

    print_results("Reverse Distillation", test_results)
    save_metrics(
        f"reverse_distillation_{CATEGORY}.json",
        {
            "model": "ReverseDistillation",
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
    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/ReverseDistillation/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()

