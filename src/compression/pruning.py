"""
SpotLess - 경량화 확장: Pruning (가지치기) 실험 스켈레톤

[현재 상태] 함수 골격 + 비구조적 pruning만 동작. 대규모 실험은 모델 구현·전이 검증 이후 진행.

Pruning 종류와 이 과제에서의 의미
  - 비구조적(unstructured): 크기가 작은 가중치를 개별적으로 0으로 만든다.
    torch.nn.utils.prune으로 바로 가능하지만, 0이 섞인 dense 텐서라서 일반 CPU/GPU에서는
    추론 속도·모델 파일 크기가 그대로다 (희소 저장/희소 연산을 따로 써야 이득).
    → "정확도가 몇 %까지 버티는가"를 보는 상한 실험용
  - 구조적(structured): 채널·필터 단위로 통째로 제거해 텐서 크기 자체가 줄어든다.
    실제 속도·크기 이득이 나는 쪽. 레이어 간 채널 의존성 처리가 필요해서
    torch-pruning(DepGraph) 라이브러리 사용을 권장 (현재 미설치 → TODO)

모델별 적용 지점
  - PatchCore / PaDiM: 사전학습 백본(model.model.feature_extractor)만 pruning.
    역전파 학습이 없어 fine-tuning으로 정확도를 회복할 수 없으므로, pruning 후
    메모리 뱅크(PatchCore)·가우시안(PaDiM)만 다시 구축한다 (재구축은 1~2분).
  - Reverse Distillation / EfficientAD / FastFlow: 학습되는 부분(디코더·student·flow)을
    pruning한 뒤 짧게 재학습(fine-tuning)해 정확도 회복 가능.
  - WinCLIP: ViT 기반 CLIP이라 채널 pruning보다 attention head pruning이 맞음 (후순위).

실행 예시 (스켈레톤 동작 확인용):
    python src/compression/pruning.py --amount 0.3
"""

import argparse

import torch
from torch import nn
from torch.nn.utils import prune


def conv_layers(module: nn.Module) -> list[tuple[nn.Module, str]]:
    """pruning 대상이 될 Conv2d 가중치 목록."""
    return [(m, "weight") for m in module.modules() if isinstance(m, nn.Conv2d)]


def apply_unstructured_pruning(module: nn.Module, amount: float) -> nn.Module:
    """전체 Conv2d 가중치 중 절댓값이 작은 amount 비율을 0으로 만든다 (global L1).

    prune.remove로 마스크를 가중치에 영구 반영해, 이후 체크포인트 저장·ONNX 변환 시
    일반 가중치처럼 다룰 수 있게 한다.
    """
    targets = conv_layers(module)
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=amount)
    for m, name in targets:
        prune.remove(m, name)
    return module


def apply_structured_pruning(module: nn.Module, amount: float, example_input: torch.Tensor) -> nn.Module:
    """채널 단위 구조적 pruning (실제 속도·크기 이득이 나는 방식).

    TODO: torch-pruning 설치 후 구현
        pip install torch-pruning
        import torch_pruning as tp
        pruner = tp.pruner.MagnitudePruner(module, example_input, importance=tp.importance.MagnitudeImportance(p=1),
                                           pruning_ratio=amount, ignored_layers=[...])
        pruner.step()
    주의: PatchCore/PaDiM은 layer2·layer3 출력 채널 수가 바뀌면 특징 차원이 바뀌므로
    메모리 뱅크를 반드시 다시 구축해야 한다.
    """
    raise NotImplementedError("구조적 pruning은 torch-pruning 설치 후 구현 예정")


def sparsity_report(module: nn.Module) -> dict[str, float]:
    """Conv2d 가중치 중 0의 비율과 전체 파라미터 수."""
    total = zeros = 0
    for m, _ in conv_layers(module):
        total += m.weight.numel()
        zeros += int((m.weight == 0).sum())
    n_params = sum(p.numel() for p in module.parameters())
    return {"conv_sparsity": round(zeros / max(total, 1), 4), "num_params": n_params}


def run_pruning_experiment(model_name: str, amount: float) -> None:
    """모델별 pruning → (재구축 또는 fine-tuning) → wood 평가 → outputs/metrics 저장.

    TODO (실험 단계에서 구현):
      1. src/models/<model_name>.py의 get_<model>_model()로 모델 생성
      2. PatchCore/PaDiM: apply_*_pruning(model.model.feature_extractor, amount) 후 engine.fit (메모리 뱅크 재구축)
         학습형 모델: 기존 wood 체크포인트 로드 → pruning → 짧은 fine-tuning
      3. engine.test → save_metrics(f"{model_name}_pruned{int(amount*100)}_wood.json", ...)
      4. 추론 시간·모델 크기는 양자화 실험(11주차)과 같은 측정 함수로 기록
    """
    raise NotImplementedError


def main() -> None:
    """스켈레톤 동작 확인: ResNet-18에 비구조적 pruning을 걸고 희소도를 출력."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--amount", type=float, default=0.3)
    args = parser.parse_args()

    import timm

    backbone = timm.create_model("resnet18", pretrained=False, features_only=True, out_indices=(1, 2, 3))
    print("before:", sparsity_report(backbone))
    apply_unstructured_pruning(backbone, args.amount)
    print("after: ", sparsity_report(backbone))
    features = backbone(torch.randn(1, 3, 256, 256))
    print("features:", [tuple(f.shape) for f in features], "(비구조적이라 shape는 그대로)")


if __name__ == "__main__":
    main()
