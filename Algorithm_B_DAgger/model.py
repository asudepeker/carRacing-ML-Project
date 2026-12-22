"""CNN policy shared by training and the submitted agent.

Input : 3 greyscale frames (now, 3 steps ago, 6 steps ago) + speed from the HUD.
Output: [steering, gas, brake].
"""
import numpy as np
import torch
from torch import nn

WARMUP_STEPS = 35          # camera zoom-in at episode start: drive straight
OFFSETS = (0, 3, 6)        # which past frames are stacked
WARMUP_ACTION = np.array([0.0, 0.5, 0.0], dtype=np.float32)


def to_gray(obs):
    return (obs.astype(np.uint16) @ np.array([77, 150, 29], dtype=np.uint16) >> 8).astype(np.uint8)


def hud_speed(obs):
    """Height of the white speed bar in the HUD, scaled to about [0, 1]."""
    white = (obs[84:96, 12:14, :] > 240).all(axis=2).any(axis=1).sum()
    return np.float32(min(white / 6.0, 1.5))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
            nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 * 8 * 8 + 1, 512), nn.ReLU(), nn.Linear(512, 3))

    def forward(self, frames, speed):
        x = self.conv(frames.float() / 255.0)
        o = self.head(torch.cat([x, speed[:, None]], dim=1))
        return torch.cat([torch.tanh(o[:, :1]), torch.sigmoid(o[:, 1:])], dim=1)


class Driver:
    """Keeps the frame history of one episode and turns observations into actions."""

    def __init__(self, net):
        self.net = net.eval()
        self.reset()

    def reset(self):
        self.history = []
        self.count = 0

    def act(self, obs):
        self.history.append(to_gray(obs))
        self.history = self.history[-(max(OFFSETS) + 1):]
        self.count += 1
        if self.count <= WARMUP_STEPS:
            return WARMUP_ACTION.copy()
        stack = np.stack([self.history[-1 - k] for k in OFFSETS])
        with torch.no_grad():
            a = self.net(torch.from_numpy(stack)[None], torch.tensor([hud_speed(obs)]))[0].numpy()
        gas, brake = float(a[1]), float(a[2])
        if brake < 0.05:                  # the network never outputs an exact zero
            brake = 0.0
        return np.array([np.clip(a[0], -1, 1), gas, brake], dtype=np.float32)
