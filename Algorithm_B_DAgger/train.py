"""DAgger training for CarRacing-v3 (resumable).

Usage:  python train.py --iters 15        (re-run the same command to resume)

Iteration 0 records the rule-based expert (with random steering disturbances so
that recovery situations appear). Later iterations let the network drive (mixed
with the expert with probability 0.5**iter); every frame is labelled with the
expert's action, added to the dataset and the network is trained further.

Outputs (in this folder): best_model.pt, checkpoint.pt, train_log.csv, data/
Training seeds are >= 10000; validation seeds 500-504; seeds 0-99 are never used.
"""
import argparse, csv, os, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
from multiprocessing import Pool
import numpy as np
import torch

from model import Net, Driver, to_gray, hud_speed, OFFSETS, WARMUP_STEPS, WARMUP_ACTION
from expert import expert_action

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CKPT, BEST, LOG = HERE / "checkpoint.pt", HERE / "best_model.pt", HERE / "train_log.csv"
VAL_SEEDS = [500, 501, 502, 503, 504]
_env, _cache = None, (None, None)


def _init_worker():
    torch.set_num_threads(1)


def _get_env():
    global _env
    if _env is None:
        import gymnasium as gym
        _env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    return _env


def _load_net(path, stamp):
    global _cache
    if _cache[0] != stamp:
        net = Net()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _cache = (stamp, net)
    return _cache[1]


def collect_episode(job):
    """Returns (grey frames, speeds, expert labels) of one episode."""
    seed, weights, stamp, beta = job
    env = _get_env()
    obs, _ = env.reset(seed=seed)
    driver = Driver(_load_net(weights, stamp)) if weights else None
    rng = np.random.default_rng(seed)
    frames, speeds, labels = [], [], []
    best, total, since, noise_left, noise = 0.0, 0.0, 0, 0, 0.0
    for t in range(1000):
        label = expert_action(env)
        net_action = driver.act(obs) if driver else None
        frames.append(to_gray(obs)); speeds.append(hud_speed(obs)); labels.append(label)
        if t < WARMUP_STEPS:
            action = WARMUP_ACTION
        elif driver is None:
            if noise_left == 0 and rng.random() < 0.02:      # disturb the expert now and then
                noise_left, noise = 8, rng.uniform(-0.6, 0.6)
            action = label.copy()
            if noise_left > 0:
                noise_left -= 1
                action[0] = np.clip(action[0] + noise, -1, 1)
        else:
            action = label if rng.random() < beta else net_action
        obs, r, term, trunc, _ = env.step(action)
        total += r
        if total > best + 1e-9:
            best, since = total, 0
        else:
            since += 1
        if term or trunc or since > 150:        # lost on the grass: stop recording
            break
    return np.stack(frames), np.array(speeds, np.float32), np.stack(labels)


def evaluate_episode(job):
    seed, weights, stamp = job
    env = _get_env()
    obs, _ = env.reset(seed=seed)
    driver = Driver(_load_net(weights, stamp))
    total = 0.0
    for _ in range(1000):
        obs, r, term, trunc, _ = env.step(driver.act(obs))
        total += r
        if term or trunc:
            break
    u = env.unwrapped
    return total, 100.0 * u.tile_visited_count / len(u.track)


class Dataset:
    def __init__(self, capacity):
        self.frames = np.empty((capacity, 96, 96), np.uint8)
        self.speeds = np.empty(capacity, np.float32)
        self.labels = np.empty((capacity, 3), np.float32)
        self.valid = []
        self.n = 0

    def add(self, frames, speeds, labels, lengths):
        m = len(frames)
        self.frames[self.n:self.n + m] = frames
        self.speeds[self.n:self.n + m] = speeds
        self.labels[self.n:self.n + m] = labels
        start = self.n
        for length in lengths:
            self.valid.extend(range(start + WARMUP_STEPS, start + length))
            start += length
        self.n += m


def train_net(net, opt, data, steps, batch, device):
    net.train()
    valid = np.array(data.valid)
    rng = np.random.default_rng(data.n)
    weight = torch.tensor([4.0, 1.0, 1.0], device=device)
    running = []
    for step in range(steps):
        idx = valid[rng.integers(0, len(valid), batch)]
        x = np.stack([data.frames[idx - k] for k in OFFSETS], axis=1)
        x = torch.from_numpy(x).to(device)
        s = torch.from_numpy(data.speeds[idx]).to(device)
        y = torch.from_numpy(data.labels[idx]).to(device)
        loss = (((net(x, s) - y) ** 2) * weight).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step >= steps - 200:
            running.append(loss.item())
    return float(np.mean(running))


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15, help="total number of DAgger iterations")
    ap.add_argument("--episodes", type=int, default=20, help="episodes collected per iteration")
    ap.add_argument("--train-steps", type=int, default=3000, help="gradient steps per iteration")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}", flush=True)
    DATA.mkdir(exist_ok=True)
    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    start, best_val, hours = 0, -1e9, 0.0
    if CKPT.exists():
        st = torch.load(CKPT, map_location=device, weights_only=True)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        start, best_val, hours = st["iter"], st["best_val"], st["hours"]
        print(f"Resuming at iteration {start}", flush=True)
    else:
        with open(LOG, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "frames", "collect_min", "train_min", "total_hours",
                                    "loss", "val_reward", "val_tiles", "best_val"])

    data = Dataset(max(args.iters, 1) * args.episodes * 1000)
    for it in range(start):                      # reload data of finished iterations
        d = np.load(DATA / f"iter_{it:02d}.npz")
        data.add(d["frames"], d["speeds"], d["labels"], d["lengths"])

    weights = HERE / "current_weights.pt"
    with Pool(args.workers, initializer=_init_worker) as pool:
        for it in range(start, args.iters):
            path = DATA / f"iter_{it:02d}.npz"
            if path.exists():                    # collected before an interruption
                d = dict(np.load(path))
            else:
                t0 = time.time()
                w = None
                if it > 0:
                    save_atomic({k: v.cpu() for k, v in net.state_dict().items()}, weights)
                    w = str(weights)
                stamp = time.time()              # tells workers to reload the weights
                jobs = [(10000 + it * args.episodes + k, w, stamp, 0.5 ** it) for k in range(args.episodes)]
                eps = pool.map(collect_episode, jobs, chunksize=1)
                d = {"frames": np.concatenate([e[0] for e in eps]),
                     "speeds": np.concatenate([e[1] for e in eps]),
                     "labels": np.concatenate([e[2] for e in eps]),
                     "lengths": np.array([len(e[0]) for e in eps]),
                     "seconds": np.array(time.time() - t0)}
                tmp = DATA / "tmp.npz"
                np.savez_compressed(tmp, **d)
                os.replace(tmp, path)
            data.add(d["frames"], d["speeds"], d["labels"], d["lengths"])
            collect_s = float(d["seconds"])
            del d

            t0 = time.time()
            loss = train_net(net, opt, data, args.train_steps, args.batch, device)
            train_s = time.time() - t0

            t0 = time.time()
            state = {k: v.cpu() for k, v in net.state_dict().items()}
            save_atomic(state, weights)
            stamp = time.time()
            res = pool.map(evaluate_episode, [(s, str(weights), stamp) for s in VAL_SEEDS], chunksize=1)
            val, tiles = np.mean(res, axis=0)
            if val > best_val:
                best_val = float(val)
                save_atomic(state, BEST)
            hours += (collect_s + train_s + time.time() - t0) / 3600
            save_atomic({"net": net.state_dict(), "opt": opt.state_dict(), "iter": it + 1,
                         "best_val": best_val, "hours": hours}, CKPT)
            with open(LOG, "a", newline="") as f:
                csv.writer(f).writerow([it, data.n, f"{collect_s/60:.2f}", f"{train_s/60:.2f}", f"{hours:.3f}",
                                        f"{loss:.4f}", f"{val:.1f}", f"{tiles:.1f}", f"{best_val:.1f}"])
            print(f"iter {it:2d}  frames {data.n:7d}  collect {collect_s/60:.1f} min  train {train_s/60:.1f} min  "
                  f"loss {loss:.4f}  val {val:6.1f}  tiles {tiles:5.1f}%  best {best_val:6.1f}", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
