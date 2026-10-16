"""
SpotLess - 경량화 확장: LoRA (Low-Rank Adaptation) 실험 스켈레톤

[현재 상태] LoRA 레이어와 주입/병합 함수만 구현. 학습 목표(loss)를 붙이는 실험 코드는 TODO.

LoRA가 이 과제에서 갖는 의미 (중요)
  LoRA는 사전학습 가중치 W를 고정하고, 작은 저랭크 행렬 B·A(rank r)만 학습해
  W + (alpha/r)·B·A 로 미세조정하는 기법이다.
  - 줄어드는 것: 학습할 파라미터 수, 학습 메모리, 도메인별로 저장할 추가 가중치 크기
  - 줄지 않는 것: 추론 시 모델 크기·속도 (병합하면 원래 모델과 같은 크기)
  → 백본 교체·pruning·양자화 같은 "추론 경량화"와는 축이 다르다.
    "학습·적응 비용 경량화"로 분류하고, Weflo 실데이터 도메인 적응(14주차)에 쓰는 것이 자연스럽다.
    예: 공통 모델 1개 + 기기/제품별 LoRA 어댑터(수 MB)만 따로 배포

모델별 적용 가능성
  - WinCLIP: CLIP ViT의 Linear 층(attention out_proj, MLP c_fc/c_proj)에 LoRA 적용 가능.
    다만 anomalib WinCLIP은 학습 단계가 없으므로, 정상 이미지로 프롬프트-이미지 정렬을
    맞추는 학습 목표를 따로 정의해야 함 (가장 큰 TODO)
  - Reverse Distillation / EfficientAD: 고정된 teacher(사전학습 인코더)에 LoRA를 걸어
    새 도메인 특징에 맞게 살짝 조정하는 실험 가능 (Conv용 LoRA 필요 → LoRAConv2d TODO)
  - PatchCore / PaDiM: 역전파 학습이 없어 LoRA를 학습시킬 목표가 없음 → 적용 대상 아님
  - peft 라이브러리를 쓰면 주입·병합을 더 간단히 할 수 있음 (현재 미설치)

실행 예시 (스켈레톤 동작 확인용):
    python src/compression/lora.py
"""

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """기존 nn.Linear를 감싸, 원래 가중치는 고정하고 저랭크 보정분만 학습한다."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))  # 0으로 시작 → 초기 출력은 원래 모델과 동일
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale

    def merged(self) -> nn.Linear:
        """학습된 보정분을 원래 가중치에 합친 일반 nn.Linear (배포용, 추가 연산 없음)."""
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        merged.weight.data = self.base.weight.data + (self.lora_b @ self.lora_a).data * self.scale
        if self.base.bias is not None:
            merged.bias.data = self.base.bias.data.clone()
        return merged


def inject_lora(module: nn.Module, target_keywords: tuple[str, ...], r: int = 4, alpha: float = 8.0) -> list[str]:
    """이름에 target_keywords가 들어간 nn.Linear를 LoRALinear로 교체하고, 교체된 이름 목록을 돌려준다.

    예) WinCLIP의 CLIP 비주얼 인코더: target_keywords=("out_proj", "c_fc", "c_proj")
    """
    replaced = []
    for name, child in list(module.named_modules()):
        if isinstance(child, nn.Linear) and any(k in name for k in target_keywords):
            parent_name, _, attr = name.rpartition(".")
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, attr, LoRALinear(child, r=r, alpha=alpha))
            replaced.append(name)
    return replaced


def merge_lora(module: nn.Module) -> nn.Module:
    """모든 LoRALinear를 병합된 nn.Linear로 되돌린다 (추론·양자화 전 단계)."""
    for name, child in list(module.named_modules()):
        if isinstance(child, LoRALinear):
            parent_name, _, attr = name.rpartition(".")
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, attr, child.merged())
    return module


def trainable_ratio(module: nn.Module) -> float:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable / max(total, 1)


def run_lora_experiment(model_name: str, r: int) -> None:
    """TODO (실험 단계에서 구현):
      1. 대상 모델 로드 (WinCLIP 또는 RD/EfficientAD의 teacher)
      2. 대상 외 파라미터 전부 requires_grad=False → inject_lora
      3. 정상 이미지로 학습 목표 정의·짧은 학습 (WinCLIP은 목표 함수 설계 필요)
      4. merge_lora → wood/tile 평가 → save_metrics(f"{model_name}_lora_r{r}_<카테고리>.json", ...)
      5. 비교 지표: 학습 파라미터 비율, 어댑터 크기(MB), 학습 시간, AUROC 변화
    """
    raise NotImplementedError


def main() -> None:
    """스켈레톤 동작 확인: 작은 MLP에 LoRA를 주입 → 학습 파라미터 비율 → 병합 후 출력 일치 확인."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))
    x = torch.randn(4, 512)
    before = net(x)

    for p in net.parameters():
        p.requires_grad = False
    replaced = inject_lora(net, target_keywords=("0", "2"), r=4)
    print("LoRA 주입:", replaced, f"학습 파라미터 비율 {trainable_ratio(net):.2%}")
    print("주입 직후 출력 동일:", torch.allclose(before, net(x)))

    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.normal_(std=0.01)  # 학습된 척 보정분을 넣어 병합 검증
    adapted = net(x)
    merge_lora(net)
    print("병합 후 출력 동일:", torch.allclose(adapted, net(x), atol=1e-5))


if __name__ == "__main__":
    main()
