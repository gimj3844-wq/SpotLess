"""
SpotLess - 합성곱 Autoencoder(AE) wood 카테고리 학습/평가 (제안서 비지도 3종 중 하나)

정상 이미지만으로 "압축 → 복원"을 학습시킨다. 정상 질감은 잘 복원되지만 학습에 없던 결함(흠집 등)은
제대로 복원되지 않으므로, 입력과 복원 결과의 픽셀 차이(복원 오차)를 그대로 결함 히트맵으로 쓴다.
  - 구조: MVTec AD 논문(Bergmann et al., CVPR 2019)의 AE 기준 모델을 256×256 입력에 맞게 한 단계 더 깊게 한 것
    (합성곱 인코더 → 100차원 병목 → 대칭 디코더). 사전학습 백본 없이 처음부터 학습
  - 손실: L2(MSE). 히트맵 = 채널 평균 제곱 오차에 가우시안 블러(σ=4), 이미지 점수 = 히트맵 최댓값
  - anomalib에는 순수 AE가 없어 AnomalibModule을 상속해 직접 구현했다. 그래서 전처리(Resize 256·Normalize)·
    지표 계산·임계값·히트맵 저장은 다른 모델과 똑같은 anomalib 파이프라인을 탄다 (공정한 비교)
  - anomalib에 에폭 상한이 없어 --max-epochs를 반드시 지정해야 한다

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/autoencoder.py --max-epochs 200
    python src/models/autoencoder.py --ckpt <체크포인트 경로>  # 학습 없이 평가만
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
from anomalib import LearningType
from anomalib.data import Batch, InferenceBatch
from anomalib.engine import Engine
from anomalib.models.components import AnomalibModule, GaussianBlur2d
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.common import RESULTS_ROOT, print_results, save_metrics, setup_run  # noqa: E402
from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

LATENT_DIM = 100  # Bergmann et al. 기준 병목 크기
LR = 2e-4


def _down(c_in: int, c_out: int, k: int, s: int, p: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, s, p), nn.LeakyReLU(0.2, inplace=True))


def _up(c_in: int, c_out: int, k: int, s: int, p: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, k, s, p), nn.LeakyReLU(0.2, inplace=True))


class ConvAutoencoderModel(nn.Module):
    """256×256×3 → 1×1×100 → 256×256×3. 학습 중에는 복원 이미지를, 평가 중에는 점수·히트맵을 돌려준다."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            _down(3, 32, 4, 2, 1),     # 128
            _down(32, 32, 4, 2, 1),    # 64
            _down(32, 32, 3, 1, 1),
            _down(32, 64, 4, 2, 1),    # 32
            _down(64, 64, 3, 1, 1),
            _down(64, 128, 4, 2, 1),   # 16
            _down(128, 128, 4, 2, 1),  # 8
            _down(128, 64, 3, 1, 1),
            _down(64, 32, 3, 1, 1),
            nn.Conv2d(32, latent_dim, 8, 1, 0),  # 1×1 병목 (활성화 없음)
        )
        self.decoder = nn.Sequential(
            _up(latent_dim, 32, 8, 1, 0),  # 8
            _down(32, 64, 3, 1, 1),
            _down(64, 128, 3, 1, 1),
            _up(128, 128, 4, 2, 1),   # 16
            _up(128, 64, 4, 2, 1),    # 32
            _down(64, 64, 3, 1, 1),
            _up(64, 32, 4, 2, 1),     # 64
            _down(32, 32, 3, 1, 1),
            _up(32, 32, 4, 2, 1),     # 128
            nn.ConvTranspose2d(32, 3, 4, 2, 1),  # 256, 정규화된 입력을 복원하므로 마지막은 선형
        )
        self.blur = GaussianBlur2d(sigma=4.0, channels=1, kernel_size=33)

    def forward(self, image: torch.Tensor) -> torch.Tensor | InferenceBatch:
        recon = self.decoder(self.encoder(image))
        if self.training:
            return recon
        anomaly_map = self.blur(((image - recon) ** 2).mean(dim=1, keepdim=True))
        pred_score = anomaly_map.flatten(1).amax(dim=1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)


class Autoencoder(AnomalibModule):
    """anomalib Engine으로 학습·평가할 수 있게 감싼 합성곱 AE."""

    def __init__(self, latent_dim: int = LATENT_DIM, lr: float = LR, **kwargs) -> None:
        super().__init__(**kwargs)
        self.save_hyperparameters(ignore=["pre_processor", "post_processor", "evaluator", "visualizer"])
        self.model = ConvAutoencoderModel(latent_dim)
        self.lr = lr
        self.loss_fn = nn.MSELoss()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)

    def training_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        del args, kwargs
        loss = self.loss_fn(self.model(batch.image), batch.image)
        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        del args, kwargs
        return batch.update(**self.model(batch.image)._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        return {"gradient_clip_val": 0, "num_sanity_val_steps": 0}

    @property
    def learning_type(self) -> LearningType:
        return LearningType.ONE_CLASS


def get_autoencoder_model() -> Autoencoder:
    return Autoencoder()


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--max-epochs", type=int, help="학습 에폭 수 (권장 200)")
    group.add_argument("--ckpt", type=Path, help="지정하면 학습을 건너뛰고 평가만 한다")
    args = parser.parse_args()

    accelerator = setup_run()
    datamodule = get_wood_datamodule()
    model = get_autoencoder_model()
    # FastFlow와 같은 이유로 검증은 마지막 에폭에 한 번만 (조기 종료 없음, MPS 픽셀 AUROC 오류 회피)
    engine = Engine(
        default_root_dir=RESULTS_ROOT,
        accelerator=accelerator,
        devices=1,
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=args.max_epochs or 1,
    )

    fit_seconds = None
    if args.ckpt is None:
        print(f"[1/2] Autoencoder ({CATEGORY}) 학습 중... (accelerator={accelerator}, max_epochs={args.max_epochs})")
        start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        fit_seconds = round(time.perf_counter() - start, 1)
    else:
        print(f"[1/2] 체크포인트 사용, 학습 생략: {args.ckpt}")

    print("[2/2] 테스트셋 평가 중...")
    start = time.perf_counter()
    test_results = engine.test(model=model, datamodule=datamodule, ckpt_path=str(args.ckpt) if args.ckpt else None)
    test_seconds = round(time.perf_counter() - start, 1)

    print_results("Autoencoder", test_results)
    save_metrics(
        f"autoencoder_{CATEGORY}.json",
        {
            "model": "Autoencoder",
            "architecture": f"Conv AE (Bergmann et al. 2019 기준, 256x256, latent {LATENT_DIM}), L2 손실",
            "category": CATEGORY,
            "max_epochs": args.max_epochs,
            "accelerator": accelerator,
            "checkpoint": str(args.ckpt) if args.ckpt else None,
            "fit_seconds": fit_seconds,
            "test_seconds": test_seconds,
        },
        test_results,
    )
    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/Autoencoder/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()
