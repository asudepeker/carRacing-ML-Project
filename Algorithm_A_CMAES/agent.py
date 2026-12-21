"""CMA-ES agent: hand-crafted road features + small MLP evolved with CMA-ES."""
from pathlib import Path
import numpy as np

from features import Policy

MODEL_DIR = Path(__file__).resolve().parent


class Agent:
    def __init__(self):
        """Load trained weights from MODEL_DIR; no retraining."""
        self.params = np.load(MODEL_DIR / "best_params.npy")
        self.policy = Policy(self.params)

    def reset(self, seed: int) -> None:
        self.policy.reset()

    def predict(self, observation: np.ndarray) -> np.ndarray:
        a = self.policy.act(observation)
        return np.array([np.clip(a[0], -1, 1), np.clip(a[1], 0, 1), np.clip(a[2], 0, 1)], dtype=np.float32)
