"""Rule-based expert driver used ONLY to label training data.

It reads the simulator internals (track centre line, car pose, velocity). The
submitted agent never imports this file and only sees RGB observations.
Steering: pure pursuit of a point ahead on the centre line.
Speed:    slow down according to how sharply the road turns ahead.
"""
import numpy as np

V_MAX, V_MIN = 100.0, 50.0
CURVE_GAIN = 45.0    # speed reduction per radian of heading change ahead
STEER_GAIN = 2.2


def expert_action(env):
    u = env.unwrapped
    track = np.asarray(u.track)                 # (N, 4): alpha, beta, x, y
    n = len(track)
    pos = np.array(u.car.hull.position)
    ang = u.car.hull.angle
    speed = float(np.hypot(*u.car.hull.linearVelocity))

    i = int(np.argmin(((track[:, 2:4] - pos) ** 2).sum(axis=1)))
    look = 3 + int(speed / 18)                  # look further ahead when fast
    d = track[(i + look) % n, 2:4] - pos
    forward = -d[0] * np.sin(ang) + d[1] * np.cos(ang)
    right = d[0] * np.cos(ang) + d[1] * np.sin(ang)
    steer = float(np.clip(STEER_GAIN * np.arctan2(right, forward), -1, 1))

    horizon = 6 + int(speed / 6)
    beta = track[(i + np.arange(0, horizon)) % n, 1]
    turn = np.abs(np.angle(np.exp(1j * (beta - beta[0])))).max()
    target = float(np.clip(V_MAX - CURVE_GAIN * turn, V_MIN, V_MAX))

    err = target - speed
    gas = float(np.clip(0.1 * err, 0.0, 1.0))
    if abs(steer) > 0.4 and speed > 45:
        gas = min(gas, 0.2)                     # avoid spinning out in turns
    brake = float(np.clip(-0.04 * err, 0.0, 0.8)) if err < -3 else 0.0
    return np.array([steer, gas, brake], dtype=np.float32)
