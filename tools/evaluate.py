"""Evaluate both agents on the same unseen tracks.

Usage (from the project root):  python tools/evaluate.py
Writes results/episodes.csv, results/summary.csv and results/hardware.txt.

Episodes run one after another in a single process so that the inference time
measurements are not disturbed by parallel work. Close other heavy programs.
"""
import argparse, csv, importlib.util, os, platform, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AGENTS = {"CMA-ES": ROOT / "Algorithm_A_CMAES", "DAgger": ROOT / "Algorithm_B_DAgger"}
TIMING_SKIP = 35       # both agents return a fixed action during the start zoom


def load_agent(name, folder):
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(f"agent_{name.replace('-', '_')}", folder / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent()


def run_episode(env, agent, seed):
    obs, _ = env.reset(seed=seed)
    agent.reset(seed)
    total, times = 0.0, []
    for step in range(1, 1001):
        t0 = time.perf_counter()
        action = agent.predict(obs)
        if step > TIMING_SKIP:
            times.append(time.perf_counter() - t0)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if terminated or truncated:
            break
    u = env.unwrapped
    completion = 100.0 * u.tile_visited_count / len(u.track)
    return total, completion, step, times


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def hardware_report():
    lines = [f"CPU: {cpu_name()} ({os.cpu_count()} logical cores)", f"OS: {platform.platform()}",
             f"Python: {platform.python_version()}", f"gymnasium: {gym.__version__}", f"numpy: {np.__version__}"]
    try:
        import torch
        lines.append(f"torch: {torch.__version__}")
        if torch.cuda.is_available():
            lines.append(f"GPU: {torch.cuda.get_device_name(0)} (agents run inference on CPU)")
    except ImportError:
        pass
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--tracks", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    summary = []
    with open(args.out / "episodes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "seed", "reward", "completion_pct", "steps", "mean_inference_ms"])
        for name, folder in AGENTS.items():
            agent = load_agent(name, folder)
            rewards, completions, all_times = [], [], []
            for seed in range(args.first_seed, args.first_seed + args.tracks):
                total, completion, steps, times = run_episode(env, agent, seed)
                ms = 1000 * float(np.mean(times)) if times else 0.0
                writer.writerow([name, seed, f"{total:.2f}", f"{completion:.2f}", steps, f"{ms:.3f}"])
                f.flush()
                rewards.append(total); completions.append(completion); all_times.extend(times)
                print(f"{name:7s} seed {seed:3d}  reward {total:7.1f}  completion {completion:5.1f}%  "
                      f"steps {steps:4d}  inference {ms:.2f} ms", flush=True)
            r, c, t = np.array(rewards), np.array(completions), 1000 * np.array(all_times)
            summary.append([name, len(r), f"{r.mean():.1f}", f"{r.std():.1f}", f"{np.median(r):.1f}",
                            f"{r.min():.1f}", f"{r.max():.1f}", f"{c.mean():.2f}", int((c >= 95).sum()),
                            f"{t.mean():.3f}", f"{np.median(t):.3f}"])
    env.close()

    header = ["agent", "tracks", "reward_mean", "reward_std", "reward_median", "reward_min", "reward_max",
              "completion_mean_pct", "tracks_ge_95pct", "inference_mean_ms", "inference_median_ms"]
    with open(args.out / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + summary)
    (args.out / "hardware.txt").write_text(hardware_report(), encoding="utf-8")
    print()
    for row in summary:
        print(", ".join(f"{k}={v}" for k, v in zip(header, row)))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
