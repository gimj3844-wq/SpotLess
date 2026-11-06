"""
SpotLess - wood로 학습한 모델의 다른 카테고리 전이 검증

재학습 없이, wood 체크포인트(메모리 뱅크·가중치·정규화 값·임계값 전부 wood 기준)를
그대로 다른 MVTec AD 카테고리 테스트셋에 적용해 평가한다.
  - AUROC: 임계값과 무관한 순수 구분 능력
  - F1: wood에서 정한 임계값을 그대로 쓴 결과 → "현장에 그대로 옮겼을 때"의 성능에 해당
결과 이미지는 results/<모델>/MVTecAD/<카테고리>/ 아래에 저장되어 wood 결과를 덮어쓰지 않는다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/evaluation/transfer.py --model patchcore --ckpt results/Patchcore/MVTecAD/wood/v1/weights/lightning/model.ckpt
    python src/evaluation/transfer.py --model padim --ckpt <경로> --category tile
"""

import argparse
import sys
import time
from pathlib import Path

from anomalib.engine import Engine

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.autoencoder import get_autoencoder_model  # noqa: E402
from models.common import RESULTS_ROOT, print_results, save_metrics, setup_run  # noqa: E402
from models.efficientad import get_efficientad_model  # noqa: E402
from models.fastflow import get_fastflow_model  # noqa: E402
from models.padim import get_padim_model  # noqa: E402
from models.patchcore import get_patchcore_model  # noqa: E402
from models.reverse_distillation import get_reverse_distillation_model  # noqa: E402
from models.winclip import get_winclip_model  # noqa: E402
from preprocessing.augment import CATEGORY as SOURCE_CATEGORY  # noqa: E402
from preprocessing.augment import get_datamodule  # noqa: E402

MODEL_FACTORIES = {
    "patchcore": get_patchcore_model,
    "padim": get_padim_model,
    "efficientad": get_efficientad_model,
    "fastflow": get_fastflow_model,
    "reverse_distillation": get_reverse_distillation_model,
    "autoencoder": get_autoencoder_model,
    "winclip": get_winclip_model,  # 프롬프트도 wood 그대로 ("... wood")
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_FACTORIES))
    parser.add_argument("--ckpt", type=Path, required=True, help="wood로 학습한 체크포인트 경로")
    parser.add_argument("--category", default="tile", help="전이 대상 MVTec AD 카테고리 (기본 tile)")
    args = parser.parse_args()

    accelerator = setup_run()
    model = MODEL_FACTORIES[args.model]()
    datamodule = get_datamodule(args.category)
    engine = Engine(default_root_dir=RESULTS_ROOT, accelerator=accelerator, devices=1)

    print(f"[전이 검증] {args.model}: {SOURCE_CATEGORY} 체크포인트 → {args.category} 테스트셋 (재학습 없음)")
    start = time.perf_counter()
    test_results = engine.test(model=model, datamodule=datamodule, ckpt_path=str(args.ckpt))
    test_seconds = round(time.perf_counter() - start, 1)

    print_results(f"{args.model} ({SOURCE_CATEGORY} → {args.category})", test_results)
    save_metrics(
        f"{args.model}_transfer_{args.category}.json",
        {
            "model": type(model).__name__,
            "source_category": SOURCE_CATEGORY,
            "target_category": args.category,
            "checkpoint": str(args.ckpt),
            "threshold_source": SOURCE_CATEGORY,
            "accelerator": accelerator,
            "test_seconds": test_seconds,
        },
        test_results,
    )


if __name__ == "__main__":
    main()
