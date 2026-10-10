"""SpotLess 개발 환경 확인용 스크립트 (anomaly conda 환경)."""
import sys

import anomalib
import timm
import torch

print("python  :", sys.executable)
print("torch   :", torch.__version__)
print("timm    :", timm.__version__)
print("anomalib:", anomalib.__version__)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device  :", device)

model = timm.create_model("resnet18", pretrained=False, features_only=True).to(device)
features = model(torch.randn(1, 3, 224, 224, device=device))
print("features:", [tuple(f.shape) for f in features])
