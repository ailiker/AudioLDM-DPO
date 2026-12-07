"""MLP reward head over concatenated CLAP and Audiobox features."""

import torch
import torch.nn as nn


class AudioboxRewardHead(nn.Module):
    def __init__(self, input_dim=2052, hidden1=256, hidden2=64, dropout=0.2):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden1, self.hidden2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden2, 1),
        )

    def forward(self, features):
        if features.shape[-1] != self.input_dim:
            raise RuntimeError(f"Expected {self.input_dim} features, got {features.shape[-1]}")
        return self.net(features).squeeze(-1)


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())
