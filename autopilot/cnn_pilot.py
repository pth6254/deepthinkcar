"""PyTorch 모델(.pt)로 카메라 프레임 → (조향, 스로틀) 추론.

preprocess() 는 학습(train.py)과 추론이 반드시 같은 것을 쓰도록 여기 한 곳에만 둔다.
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from autopilot.cnn_model import INPUT_H, INPUT_W, KIT_H, KIT_W, load_model


def preprocess(frame):
    """BGR 프레임 → 모델 입력 (120, 160, 3) uint8. 정규화는 모델 안에서 한다."""
    return cv2.resize(frame, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)


def preprocess_kit(frame):
    """키트 차선 모델 전처리: 아래 절반 → YUV → 블러 → 200x66 → 0~1. 학습(train.py)과 공용."""
    img = cv2.cvtColor(frame[frame.shape[0] // 2:], cv2.COLOR_BGR2YUV)
    img = cv2.resize(cv2.GaussianBlur(img, (3, 3), 0), (KIT_W, KIT_H))
    return img.astype(np.float32) / 255.0


class CnnPilot:
    """모델 구조로 종류를 구분한다.
    pilotnet (120,160,3) → 자체 모델: [조향, 스로틀]   /   kit (66,200,3) → 키트 차선 모델: 서보 각도(90°=직진)
    """

    def __init__(self, cfg=None, model_path=None, num_threads=2):
        if cfg is not None:
            model_path = model_path or cfg["cnn"]["model"]
            num_threads = cfg["cnn"].get("num_threads", num_threads)
        path = Path(model_path)
        if not path.is_absolute() and not path.exists():
            path = Path(__file__).resolve().parents[1] / model_path
        if not path.exists():
            raise FileNotFoundError(f"모델 파일 없음: {model_path}")
        if path.suffix != ".pt":
            raise ValueError(f"PyTorch 모델(.pt)만 지원합니다: {path.name} (training/train.py 로 다시 학습하세요)")
        self.path = path
        torch.set_num_threads(num_threads)
        self.model = load_model(path)
        self.kit = self.model.arch == "kit"
        c = cfg["control"] if cfg is not None else {}
        self.max_steer_deg = c.get("max_steer_deg", 30.0)

    def predict(self, frame):
        """BGR 프레임 → (steer -1~1, throttle -1~1)."""
        x = (preprocess_kit if self.kit else preprocess)(frame)
        with torch.inference_mode():
            y = self.model(torch.from_numpy(np.ascontiguousarray(x))[None])[0].numpy()
        if self.kit:              # 각도만 나온다. 속도는 main 의 커브 감속이 정한다
            return max(-1.0, min(1.0, (float(y[0]) - 90.0) / self.max_steer_deg)), 1.0
        return float(y[0]), float(y[1])
