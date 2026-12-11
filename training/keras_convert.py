"""키트 Keras 모델(.h5) → PyTorch 모델(.pt) 가중치 변환. TensorFlow 없이 h5py 만 쓴다.

    python training/keras_convert.py                             # models/lane_kit.h5 → models/lane_kit.pt
    python training/keras_convert.py 입력.h5 출력.pt

변환한 models/lane_kit.pt 는 저장소에 들어 있으므로 보통은 실행할 필요가 없다.
"""
import sys as _sys
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(ROOT))   # 프로젝트 루트
import json

import numpy as np
import torch

from autopilot.cnn_model import PilotNet, save_model


def load_keras_kit(path):
    """키트 PilotNet(.h5) → PyTorch PilotNet("kit")."""
    import h5py
    model = PilotNet("kit")
    convs = [m for m in model.conv if isinstance(m, torch.nn.Conv2d)]
    denses = [m for m in model.head if isinstance(m, torch.nn.Linear)]
    with h5py.File(str(path), "r") as f:
        layers = json.loads(f.attrs["model_config"])["config"]["layers"]
        names = [(l["class_name"], l["config"]["name"]) for l in layers]
        conv_names = [n for c, n in names if c == "Conv2D"]
        dense_names = [n for c, n in names if c == "Dense"]
        if len(conv_names) != len(convs) or len(dense_names) != len(denses):
            raise ValueError(f"키트 모델 구조가 아님: {path}")
        w = f["model_weights"]

        def get(name):
            g = w[name][name]
            return np.asarray(g["kernel:0"]), np.asarray(g["bias:0"])

        with torch.no_grad():
            for m, n in zip(convs, conv_names):
                k, b = get(n)                              # Keras (kh, kw, in, out) → PyTorch (out, in, kh, kw)
                m.weight.copy_(torch.from_numpy(k.transpose(3, 2, 0, 1).copy()))
                m.bias.copy_(torch.from_numpy(b))
            for m, n in zip(denses, dense_names):
                k, b = get(n)                              # Keras (in, out) → PyTorch (out, in)
                m.weight.copy_(torch.from_numpy(k.T.copy()))
                m.bias.copy_(torch.from_numpy(b))
    return model.eval()


def main():
    src = _Path(_sys.argv[1]) if len(_sys.argv) > 1 else ROOT / "models/lane_kit.h5"
    out = _Path(_sys.argv[2]) if len(_sys.argv) > 2 else src.with_suffix(".pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_model(load_keras_kit(src), out)
    print("저장:", out)


if __name__ == "__main__":
    main()
