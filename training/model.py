"""The SIGNBRIDGE classifier.

LSTM(128) → Dropout → LSTM(64) → Dropout → Dense(128) → Dense(64) → Softmax,
over a 30-frame sequence of 126-dim normalised hand landmarks.
"""
from __future__ import annotations

import torch
from torch import nn

from features import FEATURE_DIM


class SignLSTM(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = FEATURE_DIM, dropout: float = 0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, 128, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, _ = self.lstm2(x)
        x = self.drop2(x)
        return self.head(x[:, -1, :])   # logits from the final timestep


def load_for_inference(weights_path, num_classes: int) -> SignLSTM:
    model = SignLSTM(num_classes)
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    return model
