"""
SpotLess - RegAD 모델 (Huang et al., "Registration based Few-Shot Anomaly Detection", ECCV 2022)

공식 코드(MIT License, https://github.com/MediaBrain-SJTU/RegAD)의 models/stn.py, models/siamese.py,
losses/norm_loss.py, utils/funcs.py를 SpotLess 환경에 맞게 옮긴 것. 구조·초기화·손실은 원본과 같고,
바뀐 점은 다음뿐이다.
  - .cuda() 고정 제거 → MPS/CPU에서 동작
  - kornia 의존 제거 (좌우 뒤집기·90도 회전·흑백 변환을 torch 기본 연산으로 대체)
  - 위치별 마할라노비스 거리를 반복문 대신 행렬 연산으로 계산 (결과 동일, 속도·메모리 개선)

구조
  - ImageNet 사전학습 ResNet-18의 앞 3블록(layer1~3) 뒤에 STN(공간 변환: 회전+크기)을 하나씩 둔다
  - STN이 정렬한 layer3 특징을 Encoder(1x1 conv 3층) → Predictor(1x1 conv 2층)에 넣는 SimSiam 구조
  - 이상 점수용 특징은 각 STN 출력을 역변환해 원래 좌표로 되돌린 layer1~3 특징 (448채널, 56x56)
"""

import math

import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


# ---------------------------------------------------------------------------
# STN: 특징 지도를 회전·크기 변환해 정렬한다 (원본 stn_mode="rotation_scale")
# ---------------------------------------------------------------------------
class STNModule(nn.Module):
    def __init__(self, in_num: int, block_index: int) -> None:
        super().__init__()
        feat_size = 56 // (4 * block_index)
        self.conv = nn.Sequential(
            conv3x3(in_num, 64), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
            conv3x3(64, 16), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
        )
        self.fc = nn.Sequential(nn.Linear(16 * feat_size * feat_size, 1024), nn.ReLU(True), nn.Linear(1024, 3))
        # 마지막 층을 0으로, 편향을 (각도 0, 크기 1, 1)로 두어 학습 전에는 항등 변환이 되게 한다
        self.fc[2].weight.data.zero_()
        self.fc[2].bias.data.copy_(torch.tensor([0, 1, 1], dtype=torch.float))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = self.fc(self.conv(x).flatten(1))
        angle, sx, sy = theta[:, 0], theta[:, 1], theta[:, 2]
        zeros = torch.zeros_like(angle)
        theta1 = torch.stack(
            [
                torch.stack([torch.cos(angle) * sx, -torch.sin(angle), zeros], dim=1),
                torch.stack([torch.sin(angle), torch.cos(angle) * sy, zeros], dim=1),
            ],
            dim=1,
        )  # (B, 2, 3)
        grid = F.affine_grid(theta1, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False), theta1


def _inverse_affine(theta: torch.Tensor) -> torch.Tensor:
    """(B,2,3) 아핀 행렬의 역변환. 3x3 역행렬은 CPU에서 계산 (MPS linalg 지원 차이 회피)."""
    b = theta.shape[0]
    bottom = torch.tensor([0.0, 0.0, 1.0]).expand(b, 1, 3)
    full = torch.cat([theta.detach().cpu(), bottom], dim=1)
    return torch.linalg.inv(full)[:, :2, :].to(theta.device)


def _warp(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)


class STNResNet18(nn.Module):
    """ResNet-18 layer1~3 + 블록별 STN. forward 후 self.stn{1,2,3}_output에 원래 좌표로 되돌린 특징을 남긴다."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = base.conv1, base.bn1, base.relu, base.maxpool
        self.layer1, self.layer2, self.layer3 = base.layer1, base.layer2, base.layer3
        self.stn1, self.stn2, self.stn3 = STNModule(64, 1), STNModule(128, 2), STNModule(256, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x, t1 = self.stn1(self.layer1(x))
        i1 = _inverse_affine(t1)
        self.stn1_output = _warp(x.detach(), i1)

        x, t2 = self.stn2(self.layer2(x))
        i2 = _inverse_affine(t2)
        self.stn2_output = _warp(_warp(x.detach(), i2), i1)

        out, t3 = self.stn3(self.layer3(x))
        i3 = _inverse_affine(t3)
        self.stn3_output = _warp(_warp(_warp(out.detach(), i3), i2), i1)
        return out


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            conv1x1(256, 256), nn.BatchNorm2d(256), nn.ReLU(),
            conv1x1(256, 256), nn.BatchNorm2d(256), nn.ReLU(),
            conv1x1(256, 256),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(conv1x1(256, 256), nn.BatchNorm2d(256), nn.ReLU(), conv1x1(256, 256))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def cos_loss(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """음의 코사인 유사도 (z는 stop-gradient). 위치별로 계산해 평균."""
    return -F.cosine_similarity(p, z.detach(), dim=1).mean()


def registration_loss(stn, enc, pred, query: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """에피소드 손실: query (B,C,H,W)를 K장 support (B,K,C,H,W)의 평균 특징에 정렬 (대칭 SimSiam)."""
    b, k = support.shape[:2]
    q_feat = stn(query)
    s_feat = stn(support.flatten(0, 1))
    s_feat = s_feat.view(b, k, *s_feat.shape[1:]).mean(dim=1)
    z1, z2 = enc(q_feat), enc(s_feat)
    p1, p2 = pred(z1), pred(z2)
    return cos_loss(p1, z2) / 2 + cos_loss(p2, z1) / 2


# ---------------------------------------------------------------------------
# 테스트 시 적응: support K장 증강 → 위치별 가우시안 → 마할라노비스 거리
# ---------------------------------------------------------------------------
def _affine(x: torch.Tensor, mat: list[list[float]]) -> torch.Tensor:
    theta = torch.tensor(mat, dtype=x.dtype, device=x.device)[None].repeat(x.shape[0], 1, 1)
    return _warp(x, theta)


def augment_support(support: torch.Tensor) -> torch.Tensor:
    """원본 test()와 같은 증강: 원본 + 소각도 회전 8 + 이동 8 + 좌우 뒤집기 + 흑백 + 90/180/270도 회전 → K x 22장."""
    out = [support]
    for a in [-math.pi / 4, -3 * math.pi / 16, -math.pi / 8, -math.pi / 16, math.pi / 16, math.pi / 8, 3 * math.pi / 16, math.pi / 4]:
        out.append(_affine(support, [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]]))
    for a, b in [(0.2, 0.2), (-0.2, 0.2), (-0.2, -0.2), (0.2, -0.2), (0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]:
        out.append(_affine(support, [[1, 0, a], [0, 1, b]]))
    out.append(torch.flip(support, dims=[3]))
    grey = (0.299 * support[:, 0] + 0.587 * support[:, 1] + 0.114 * support[:, 2]).unsqueeze(1)  # kornia rgb_to_grayscale와 같은 가중치
    out.append(grey.repeat(1, 3, 1, 1))
    for k in (1, 2, 3):
        out.append(torch.rot90(support, k=k, dims=(2, 3)))
    return torch.cat(out, dim=0)


def embedding_concat(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """PaDiM/RegAD 방식: 저해상도 특징 y를 x 해상도로 맞춰 채널 방향으로 붙인다."""
    b, c1, h1, w1 = x.shape
    _, c2, h2, w2 = y.shape
    s = h1 // h2
    x = F.unfold(x, kernel_size=s, stride=s).view(b, c1, -1, h2, w2)
    z = torch.cat([x, y.unsqueeze(2).expand(-1, -1, x.shape[2], -1, -1)], dim=1)
    z = z.view(b, -1, h2 * w2)
    return F.fold(z, kernel_size=s, output_size=(h1, w1), stride=s)


@torch.no_grad()
def registered_embedding(stn: STNResNet18, images: torch.Tensor, device: str, batch_size: int = 32) -> torch.Tensor:
    """STN으로 정렬 후 원래 좌표로 되돌린 layer1~3 특징 (N, 448, 56, 56), CPU에 모은다."""
    stn.eval()
    feats = []
    for i in range(0, len(images), batch_size):
        stn(images[i : i + batch_size].to(device))
        e = embedding_concat(stn.stn1_output, stn.stn2_output)
        e = embedding_concat(e, stn.stn3_output)
        feats.append(e.cpu())
    return torch.cat(feats)


@torch.no_grad()
def gaussian_scores(support_emb: torch.Tensor, query_emb: torch.Tensor, image_size: int, eps: float = 0.01,
                    chunk: int = 256) -> torch.Tensor:
    """위치별 다변량 가우시안(평균, 공분산 + eps*I) 추정 후 query 각 위치의 마할라노비스 거리.

    원본은 위치마다 반복문으로 계산했지만, 여기서는 위치 chunk 단위로 묶어 한꺼번에 계산한다 (CPU).
    반환: 이상 지도 (N, image_size, image_size), 원본처럼 bilinear 업샘플 + sigma=4 가우시안 블러 적용.
    """
    n_s, c, h, w = support_emb.shape
    s = support_emb.view(n_s, c, h * w).permute(2, 0, 1)  # (HW, Ns, C)
    q = query_emb.view(query_emb.shape[0], c, h * w).permute(2, 0, 1)  # (HW, Nq, C)
    eye = torch.eye(c)
    dists = []
    for i in range(0, h * w, chunk):
        sc = s[i : i + chunk]
        mean = sc.mean(dim=1, keepdim=True)  # (P, 1, C)
        centered = sc - mean
        cov = centered.transpose(1, 2) @ centered / (n_s - 1) + eps * eye  # (P, C, C)
        cov_inv = torch.linalg.inv(cov)
        delta = q[i : i + chunk] - mean  # (P, Nq, C)
        m = torch.einsum("pnc,pcd,pnd->pn", delta, cov_inv, delta).clamp_min(0)
        dists.append(m.sqrt())
    dist = torch.cat(dists).T.reshape(-1, 1, h, w)  # (Nq, 1, H, W)
    maps = F.interpolate(dist, size=image_size, mode="bilinear", align_corners=False).squeeze(1).numpy()
    for i in range(maps.shape[0]):
        maps[i] = gaussian_filter(maps[i], sigma=4)
    return torch.from_numpy(maps)


def regad_fewshot_scores(stn: STNResNet18, support_images: torch.Tensor, query_images: torch.Tensor,
                         device: str, image_size: int = 224) -> torch.Tensor:
    """K장 support로 정상 분포를 추정하고 query 이상 지도를 돌려준다 (재학습 없음)."""
    support_aug = augment_support(support_images)
    s_emb = registered_embedding(stn, support_aug, device)
    q_emb = registered_embedding(stn, query_images, device)
    return gaussian_scores(s_emb, q_emb, image_size)


def image_scores_from_maps(maps: torch.Tensor) -> torch.Tensor:
    """원본과 같이 이미지 점수 = 이상 지도의 최댓값."""
    return maps.flatten(1).max(dim=1).values
