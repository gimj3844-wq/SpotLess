"""
SpotLess - RegAD 에피소딕 메타학습 (leave-one-out)

대상 카테고리(예: tile)를 뺀 MVTec AD 14개 카테고리를 "서로 다른 태스크"로 보고 메타학습한다.
에피소드 = 한 카테고리에서 query 정상 이미지 묶음(최대 32장) + query마다 같은 카테고리 정상 K장(support).
query 특징을 support K장의 평균 특징에 정렬(registration)하도록 학습하므로, 새 카테고리에서도
"정상 K장과 비교해 다른 곳 찾기"가 잘 되는 특징 공간을 배우게 된다. 결함 라벨은 쓰지 않는다.

RegAD 공식 train.py와의 차이
  - 공식 코드는 매 에폭 "대상 카테고리 테스트셋"으로 평가해 가장 좋은 에폭을 저장한다 (테스트 누수).
    여기서는 대상 카테고리를 학습 중 전혀 보지 않고, 고정 에폭의 최종 모델을 저장한다.
  - 에폭별 손실·시간을 train_log.json에 남긴다 (학습 곡선 확인용).
  - --micro-batch로 한 에피소드를 나눠 계산할 수 있다 (K=8에서 MacBook 메모리 부족 대비, 기울기는 누적).
그 외 하이퍼파라미터는 공식 기본값: 50에폭, query 32장, SGD lr 1e-4 momentum 0.9, 에폭 단위 cosine.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/metalearning/train_regad.py --target tile --shot 2
    python src/metalearning/train_regad.py --target tile --shot 2 --epochs 1 --max-episodes 10  # 시간 측정용
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from metalearning.data import MVTEC_CATEGORIES, load_category, to_float  # noqa: E402
from metalearning.regad_model import Encoder, Predictor, STNResNet18, registration_loss  # noqa: E402
from models.common import RESULTS_ROOT, setup_run  # noqa: E402


def build_episodes(train_sets: dict[str, torch.Tensor], shot: int, batch: int) -> list[tuple[str, list[int], list[list[int]]]]:
    """공식 FSAD_Dataset_train.shuffle_dataset과 같은 구성: 카테고리별로 섞어 batch장씩 query로 묶고,
    query마다 자기 자신을 제외한 같은 카테고리 정상 이미지 K장을 support로 고른다."""
    episodes = []
    for cat, images in train_sets.items():
        n = len(images)
        order = list(range(n))
        random.shuffle(order)
        for start in range(0, n, batch):
            queries = order[start : start + batch]
            supports = [random.sample([i for i in range(n) if i != q], shot) for q in queries]
            episodes.append((cat, queries, supports))
    random.shuffle(episodes)
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, choices=MVTEC_CATEGORIES, help="메타학습에서 뺄 대상 카테고리")
    parser.add_argument("--shot", type=int, required=True, help="에피소드 support 장수 K")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32, help="에피소드당 query 장수")
    parser.add_argument("--micro-batch", type=int, default=None, help="메모리 부족 시 에피소드를 나눠 계산할 query 장수")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--max-episodes", type=int, default=None, help="에폭당 에피소드 수 제한 (시간 측정용)")
    args = parser.parse_args()

    device = setup_run()
    random.seed(42)
    sources = [c for c in MVTEC_CATEGORIES if c != args.target]
    print(f"[RegAD 메타학습] target={args.target} (학습에서 제외), shot={args.shot}, device={device}")
    print(f"  메타학습 카테고리 {len(sources)}개: {', '.join(sources)}")
    train_sets = {c: load_category(c)["train_images"] for c in sources}
    print(f"  정상 이미지 {sum(len(v) for v in train_sets.values())}장 로드 완료")

    stn, enc, pred = STNResNet18(pretrained=True).to(device), Encoder().to(device), Predictor().to(device)
    params = list(stn.parameters()) + list(enc.parameters()) + list(pred.parameters())
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum)
    micro = args.micro_batch or args.batch_size

    out_dir = RESULTS_ROOT / "RegAD" / args.target / f"k{args.shot}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"target": args.target, "shot": args.shot, "epochs": args.epochs, "batch_size": args.batch_size,
           "micro_batch": micro, "lr": args.lr, "source_categories": sources, "device": device, "history": []}

    total_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        # 공식 코드와 같은 에폭 단위 cosine 스케줄 (epoch=1..E)
        lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * epoch / args.epochs))
        for g in optimizer.param_groups:
            g["lr"] = lr
        stn.train(); enc.train(); pred.train()
        episodes = build_episodes(train_sets, args.shot, args.batch_size)
        if args.max_episodes:
            episodes = episodes[: args.max_episodes]

        start, loss_sum, n_seen = time.perf_counter(), 0.0, 0
        for cat, queries, supports in episodes:
            images = train_sets[cat]
            optimizer.zero_grad()
            for s in range(0, len(queries), micro):
                q_idx, s_idx = queries[s : s + micro], supports[s : s + micro]
                query = to_float(images[q_idx]).to(device)
                support = to_float(images[torch.tensor(s_idx).flatten()]).view(len(q_idx), args.shot, 3, *query.shape[2:]).to(device)
                loss = registration_loss(stn, enc, pred, query, support) * (len(q_idx) / len(queries))
                loss.backward()
                loss_sum += loss.item() * len(queries)
            optimizer.step()
            n_seen += len(queries)
        sec = time.perf_counter() - start
        epoch_loss = loss_sum / max(n_seen, 1)
        log["history"].append({"epoch": epoch, "loss": round(epoch_loss, 5), "lr": lr, "seconds": round(sec, 1),
                               "episodes": len(episodes)})
        print(f"  epoch {epoch}/{args.epochs} loss={epoch_loss:.4f} lr={lr:.2e} {sec:.0f}s ({len(episodes)} episodes)", flush=True)

    log["fit_seconds"] = round(time.perf_counter() - total_start, 1)
    torch.save({"STN": stn.state_dict(), "ENC": enc.state_dict(), "PRED": pred.state_dict()}, out_dir / "model.pt")
    (out_dir / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2))
    print(f"[saved] {out_dir / 'model.pt'} (학습 {log['fit_seconds']}초)")


if __name__ == "__main__":
    main()
