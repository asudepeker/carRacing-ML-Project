"""Feature extraction + small neural controller for the CMA-ES agent.

The 96x96 RGB observation is reduced to a handful of numbers:
  * N_RAYS "distance to the road edge" rays fanned out in front of the car
  * the car speed read from the white speed bar of the HUD
  * the previous steering command
A tiny MLP maps these features to [steering, gas, brake]; its weights are the
parameters optimised by CMA-ES (see train.py).
"""
import numpy as np

CAR_X, CAR_Y = 48.0, 70.0          # car position in the 96x96 observation
RAY_ANGLES_DEG = (-80, -60, -40, -25, -12, 0, 12, 25, 40, 60, 80)
RAY_R = np.arange(6.0, 60.0, 1.5)  # sample radii along each ray (pixels)
N_RAYS = len(RAY_ANGLES_DEG)
N_IN = N_RAYS + 2                  # rays + speed + previous steering
N_HID = 10
N_PARAMS = N_IN * N_HID + N_HID + N_HID * 3 + 3
WARMUP_STEPS = 35                  # camera zoom-in at episode start: drive straight

# Pre-computed ray sampling pixels
_rows, _cols = [], []
for _a in RAY_ANGLES_DEG:
    _t = np.deg2rad(_a)
    _cols.append(np.rint(CAR_X + np.sin(_t) * RAY_R).astype(int))
    _rows.append(np.rint(CAR_Y - np.cos(_t) * RAY_R).astype(int))
_ROWS, _COLS = np.array(_rows), np.array(_cols)
_VALID = (_ROWS >= 0) & (_ROWS < 84) & (_COLS >= 0) & (_COLS < 96)
_ROWS_C, _COLS_C = np.clip(_ROWS, 0, 83), np.clip(_COLS, 0, 95)


def road_mask(obs):
    """True where the pixel is grey road (R~G~B~100-110)."""
    o = obs.astype(np.int16)
    r, g, b = o[..., 0], o[..., 1], o[..., 2]
    return (np.abs(r - g) <= 6) & (np.abs(g - b) <= 6) & (r >= 90) & (r <= 125)


def extract(obs):
    """Return (ray_distances in [0,1] (N_RAYS,), speed in ~[0,1])."""
    road = road_mask(obs)
    on_road = road[_ROWS_C, _COLS_C] & _VALID               # (N_RAYS, n_samples)
    off = ~on_road
    first = np.where(off.any(axis=1), off.argmax(axis=1), len(RAY_R))
    dist = np.where(first < len(RAY_R), RAY_R[np.minimum(first, len(RAY_R) - 1)], RAY_R[-1] + 1.5)
    dist = dist / (RAY_R[-1] + 1.5)
    white = (obs[84:96, 12:14, :] > 240).all(axis=2).any(axis=1).sum()   # bar height in px
    speed = min(white / 6.0, 1.5)
    return dist.astype(np.float32), float(speed)


class Policy:
    def __init__(self, params):
        p = np.asarray(params, dtype=np.float64)
        i = 0
        self.w1 = p[i:i + N_IN * N_HID].reshape(N_IN, N_HID); i += N_IN * N_HID
        self.b1 = p[i:i + N_HID]; i += N_HID
        self.w2 = p[i:i + N_HID * 3].reshape(N_HID, 3); i += N_HID * 3
        self.b2 = p[i:i + 3]
        self.reset()

    def reset(self):
        self.t = 0
        self.prev_steer = 0.0

    def act(self, obs):
        self.t += 1
        if self.t <= WARMUP_STEPS:
            return np.array([0.0, 0.5, 0.0], dtype=np.float32)
        dist, speed = extract(obs)
        x = np.concatenate([dist, [speed, self.prev_steer]])
        h = np.tanh(x @ self.w1 + self.b1)
        o = np.tanh(h @ self.w2 + self.b2)
        steer = float(o[0])
        brake = float(max(0.0, o[2]))
        gas = float((o[1] + 1.0) / 2.0) * (1.0 - brake)
        self.prev_steer = steer
        return np.array([steer, gas, brake], dtype=np.float32)
