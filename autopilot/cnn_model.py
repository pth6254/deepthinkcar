"""PyTorch 주행 모델 (PilotNet). 학습(train.py)과 추론(cnn_pilot.py)이 같은 정의를 쓴다.

두 가지 구조가 있다.
    "pilotnet": 자체 모델.  입력 (120,160,3) 0~255 → [조향, 스로틀] (tanh)
    "kit":      키트 차선 모델(lane_kit). 입력 (66,200,3) 0~1 → 서보 각도 1개 (90° = 직진)

입력은 OpenCV 이미지처럼 채널이 마지막인 (N, H, W, 3) 이다. 모델 안에서 (N, 3, H, W) 로 바꾼다.
모델 파일(.pt)에는 구조 이름과 가중치(state_dict)만 저장한다.
"""
import torch
from torch import nn

INPUT_W, INPUT_H = 160, 120
KIT_W, KIT_H = 200, 66                # 키트 차선 모델(lane_kit) 입력 크기

_CONVS = ((24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1))   # (채널, 커널, 스트라이드)
_DENSE = (100, 50, 10)


class PilotNet(nn.Module):
    def __init__(self, arch="pilotnet"):
        super().__init__()
        if arch == "pilotnet":
            (h, w), act, outputs = (INPUT_H, INPUT_W), nn.ReLU, 2
        elif arch == "kit":
            (h, w), act, outputs = (KIT_H, KIT_W), nn.ELU, 1
        else:
            raise ValueError(f"알 수 없는 모델 구조: {arch}")
        self.arch, self.input_shape = arch, (h, w, 3)

        conv, c_in = [], 3
        for i, (c, k, s) in enumerate(_CONVS):
            if arch == "kit" and i == 4:                  # 키트 모델은 마지막 합성곱 앞에도 Dropout
                conv.append(nn.Dropout(0.2))
            conv += [nn.Conv2d(c_in, c, k, s), act()]
            c_in = c
        self.conv = nn.Sequential(*conv)
        with torch.no_grad():
            d_in = self.conv(torch.zeros(1, 3, h, w)).numel()

        head = [nn.Dropout(0.2)]
        for d in _DENSE:
            head += [nn.Linear(d_in, d), act()]
            d_in = d
        head.append(nn.Linear(d_in, outputs))
        if arch == "pilotnet":
            head.append(nn.Tanh())
        self.head = nn.Sequential(*head)

    def forward(self, x):
        """x: (N, H, W, 3). pilotnet 은 0~255 값 그대로, kit 은 0~1."""
        x = x.float()
        if self.arch == "pilotnet":
            x = x / 127.5 - 1.0                           # 정규화는 모델 안에서 한다
        x = self.conv(x.permute(0, 3, 1, 2))
        return self.head(x.permute(0, 2, 3, 1).flatten(1))   # (H, W, C) 순서로 펼친다 (키트 모델 가중치와 같은 순서)


def save_model(model, path):
    torch.save({"arch": model.arch, "state_dict": model.state_dict()}, str(path))


def load_model(path):
    """.pt → 추론 모드(eval) 모델."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model = PilotNet(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
