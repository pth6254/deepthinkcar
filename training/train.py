"""AI 주행 모델 학습 (PyTorch. 결과는 매번 새 파일 models/…_날짜_시간.pt).

    python training/train.py                       # 키트 모델 추가 학습 (추천, 정답 = OpenCV 조향)
    python training/train.py --labels human        # 키트 모델을 사람 조향으로 추가 학습
    python training/train.py --from-scratch        # 새 모델 학습 (정답 = 녹화된 조향·속도, 데이터 많이 필요)
    python training/train.py --test 20261125_104045   # 이 녹화는 학습에 쓰지 않고 시험용으로만
    python training/train.py --convert-only        # 학습 없이 키트 Keras 모델(.h5)을 .pt 로 변환만

녹화마다 마지막 15% 를 검증에 쓴다. 조향 정답으로 AI 자신의 조향(mode=cnn)은 쓰지 않는다.
"""
import sys as _sys
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(ROOT))   # 프로젝트 루트
import argparse
import copy
import csv
import random
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from autopilot.cnn_model import PilotNet, load_model, save_model
from autopilot.cnn_pilot import CnnPilot, preprocess, preprocess_kit
from autopilot.lane_detect import LaneDetector
from config import load_config


# ---------------- 데이터 ----------------
def load_session(log, cfg, labels):
    """→ [(BGR 이미지, 조향 -1~1, 스로틀)]"""
    det, out = LaneDetector(cfg), []
    c, both = cfg["control"], 99
    lim = c.get("normal_steer_deg", c["max_steer_deg"])
    with open(log, newline="") as f:
        for row in csv.DictReader(f):
            throttle = float(row["throttle"])
            if throttle < 0.01 or (labels == "human" and row.get("mode") == "cnn"):
                continue                                   # 정지/후진, AI 자신의 조향은 제외
            img = cv2.imread(str(log.parent / row["image"]))
            if img is None:
                continue
            steer = float(np.clip(float(row["steer"]) * float(row.get("max_steer_deg") or 30.0) / c["max_steer_deg"], -1, 1))
            if labels == "opencv":
                r = det.process(img)
                if not r.detected or r.held:
                    continue
                if r.left and r.right:
                    both = 0
                else:                                      # 한쪽만 보이면, 양쪽이 보인 직후(0.5초)까지만 믿는다
                    both += 1
                    if both > 10:
                        continue
                steer = float(np.clip(c["kp"] * r.error, -lim, lim) / c["max_steer_deg"])
            out.append((img, steer, throttle))
    return out


def load_data(root, cfg, labels, test_names):
    tr, va, te, missing = [], [], [], set(test_names)
    for log in sorted(_Path(root).rglob("log.csv")):
        rows, name = load_session(log, cfg, labels), log.parent.name
        missing.discard(name)
        if name in test_names:
            te += rows
        else:
            cut = len(rows) - int(len(rows) * 0.15)        # 인접 프레임이 섞이지 않게 시간순 분할
            tr += rows[:cut]
            va += rows[cut:]
        print(f"  {name}: {len(rows)}장{' (시험용)' if name in test_names else ''}")
    if missing:
        raise SystemExit(f"시험용 녹화를 찾을 수 없음: {', '.join(sorted(missing))}")
    return tr, va, te


def arrays(rows, kit, max_deg):
    """좌우반전을 더해 (x, y) 로. kit: 각도 1개 / 자체 모델: [조향, 스로틀]"""
    xs, ys = [], []
    for img, s, t in rows:
        for im, st in ((img, s), (np.ascontiguousarray(img[:, ::-1]), -s)):
            xs.append(preprocess_kit(im) if kit else preprocess(im))
            ys.append((90.0 + max_deg * st,) if kit else (st, t))
    return np.asarray(xs), np.asarray(ys, np.float32)


# ---------------- 모델 ----------------
def load_base(path):
    """추가 학습의 시작 모델. .pt 또는 키트 Keras 모델(.h5)."""
    if str(path).endswith(".h5"):
        from training.keras_convert import load_keras_kit
        return load_keras_kit(path)
    return load_model(path)


def evaluate(model, x, y, batch_size=256):
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            xb, yb = torch.from_numpy(x[i:i + batch_size]), torch.from_numpy(y[i:i + batch_size])
            total += F.mse_loss(model(xb), yb, reduction="sum").item() / y.shape[1]
    return total / len(x)


def fit(model, xt, yt, xv, yv, lr, epochs, batch_size=32, patience=5):
    """MSE 학습. 검증 손실이 patience 에포크 동안 좋아지지 않으면 멈추고 가장 좋았던 가중치로 되돌린다."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best, best_state, wait = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        t0, total = time.time(), 0.0
        model.train()
        order = torch.randperm(len(xt)).numpy()
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb, yb = torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx])
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = evaluate(model, xv, yv)
        print(f"Epoch {ep}/{epochs} - {time.time() - t0:.0f}s - loss: {total / len(order):.4f} - val_loss: {val:.4f}")
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                print(f"조기 종료 (가장 좋은 val_loss {best:.4f})")
                break
    model.load_state_dict(best_state)
    return model.eval()


def steer_error(path, rows, cfg):
    """실제 주행과 같은 추론 경로로 잰 조향 오차(°). 좌우반전도 포함."""
    pilot, err = CnnPilot(cfg, model_path=str(path)), []
    for img, s, _ in rows:
        for im, st in ((img, s), (np.ascontiguousarray(img[:, ::-1]), -s)):
            err.append(abs(float(np.clip(pilot.predict(im)[0], -1, 1)) - st))
    return float(np.mean(err)) * cfg["control"]["max_steer_deg"]


def main():
    ap = argparse.ArgumentParser(description="AI 주행 모델 학습")
    ap.add_argument("--from-scratch", action="store_true", help="키트 모델 대신 새 모델을 처음부터 학습")
    ap.add_argument("--labels", choices=("opencv", "human"), help="정답 조향 (기본: 추가 학습 opencv, 새 모델 human)")
    ap.add_argument("--test", nargs="*", default=[], metavar="녹화이름", help="시험용으로만 쓸 녹화 폴더 이름")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--base", default=str(ROOT / "models/lane_kit.pt"), help="추가 학습의 시작 모델(.pt, 키트 .h5 도 가능)")
    ap.add_argument("--out", help="결과 파일 (기본: models/ 아래 날짜별)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--min-images", type=int, default=300)
    ap.add_argument("--convert-only", action="store_true")
    args = ap.parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    cfg, kit = load_config(), not args.from_scratch

    if args.convert_only:
        if args.from_scratch:
            ap.error("--convert-only 는 키트 모델용")
        from training.keras_convert import load_keras_kit
        src = args.base if args.base.endswith(".h5") else ROOT / "models/lane_kit.h5"
        out = _Path(args.out or ROOT / "models/lane_kit.pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        save_model(load_keras_kit(src), out)
        return print("저장:", out)

    labels = args.labels or ("opencv" if kit else "human")
    print(f"{'키트 모델 추가 학습' if kit else '새 모델 학습'} | 정답: {labels}")
    tr, va, te = load_data(args.data, cfg, labels, set(args.test))
    if len(tr) < args.min_images or not va:
        raise SystemExit(f"학습에 쓸 사진이 {len(tr)}장뿐입니다 (최소 {args.min_images}장)")
    max_deg = cfg["control"]["max_steer_deg"]
    (xt, yt), (xv, yv) = arrays(tr, kit, max_deg), arrays(va, kit, max_deg)
    print(f"학습 {len(tr)}장, 검증 {len(va)}장, 시험 {len(te)}장 (좌우반전으로 2배)")

    if kit:
        model = load_base(args.base)
        if model.arch != "kit":
            raise SystemExit(f"추가 학습은 키트 모델에서만 시작합니다: {args.base}")
        model.conv.requires_grad_(False)                   # 합성곱층은 고정, 뒤쪽 층만 학습
    else:
        model = PilotNet("pilotnet")
    fit(model, xt, yt, xv, yv, 1e-4 if kit else 1e-3, args.epochs or (30 if kit else 40))

    out = _Path(args.out) if args.out else ROOT / f"models/{'lane' if kit else 'scratch'}_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, out)
    print("저장:", out)

    rows, kind = (te, "시험용 녹화") if te else (va, "검증 구간")
    current = _Path(cfg["cnn"]["model"])
    current = current if current.is_absolute() else ROOT / current
    new = steer_error(out, rows, cfg)
    print(f"\n[{kind} {len(rows)}장] 조향 오차 (작을수록 좋음)\n  새 모델   {new:.1f}°  {out.name}")
    if current.exists():
        old = steer_error(current, rows, cfg)
        print(f"  현재 모델 {old:.1f}°  {current.name}")
        print("→ 좋아졌습니다. config.yaml 의 cnn.model 을 바꾸고 주행으로 확인하세요:" if new < old else
              "→ 좋아지지 않았습니다. 현재 모델을 그대로 쓰는 것을 권장합니다. 새 모델:",
              out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)
    if not te:
        print("※ 현재 모델이 이 녹화로 학습된 적이 있으면 공정하지 않습니다. --test 로 시험용 녹화를 지정하세요")


if __name__ == "__main__":
    main()
