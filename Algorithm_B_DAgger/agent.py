"""DAgger agent: CNN trained by imitating a rule-based expert."""
from pathlib import Path
import numpy as np
import torch

from model import Net, Driver

MODEL_DIR = Path(__file__).resolve().parent


class Agent:
    def __init__(self):
        """Load trained weights from MODEL_DIR (runs on CPU); no retraining."""
        net = Net()
        net.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu", weights_only=True))
        self.driver = Driver(net)

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)
        self.driver.reset()

    def predict(self, observation: np.ndarray) -> np.ndarray:
        return self.driver.act(observation)
