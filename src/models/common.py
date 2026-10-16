"""
SpotLess - 모델 스크립트 공통 유틸

모든 모델이 같은 방식으로 디바이스를 고르고, 같은 형식으로 지표를 저장해야
outputs/metrics/*.json을 모아 공정하게 비교할 수 있다.
"""

import json
from pathlib import Path

import torch
from lightning.pytorch import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
RESULTS_ROOT = PROJECT_ROOT / "results"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

SEED = 42  # 실행마다 수치가 흔들리지 않도록 모든 모델에 같은 시드를 쓴다


def setup_run() -> str:
    """시드를 고정하고 사용할 accelerator 이름을 돌려준다."""
    seed_everything(SEED, workers=True)
    return "mps" if torch.backends.mps.is_available() else "cpu"


def print_results(title: str, test_results: list[dict]) -> None:
    print(f"\n=== {title} 평가 결과 ===")
    for result in test_results:
        for key, value in result.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


def save_metrics(filename: str, info: dict, test_results: list[dict]) -> Path:
    """세션이 끊겨도 결과가 남도록 지표를 outputs/metrics/<filename>에 저장한다."""
    metrics_path = METRICS_DIR / filename
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**info, "seed": SEED, "metrics": test_results[0] if test_results else {}}
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\n[saved] 평가 지표 -> {metrics_path}")
    return metrics_path
