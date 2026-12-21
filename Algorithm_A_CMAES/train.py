"""CMA-ES training for CarRacing-v3 (resumable).

Usage:  python train.py --hours 6          (re-run the same command to resume)
Outputs (in this folder): best_params.npy, state.pkl, train_log.csv
Training seeds are >= 1000; validation seeds 500-504; seeds 0-99 are kept for the
final comparison and never used here.
"""
import argparse, csv, os, pickle, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
from multiprocessing import Pool
import numpy as np

from features import Policy, N_PARAMS

HERE = Path(__file__).resolve().parent
PATIENCE = 120          # stop an episode after this many steps without a new tile
VAL_SEEDS = [500, 501, 502, 503, 504]
_env = None


def run_episode(params, seed):
    global _env
    import gymnasium as gym
    if _env is None:
        _env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    obs, _ = _env.reset(seed=seed)
    pol = Policy(params)
    total, best, since = 0.0, 0.0, 0
    for _ in range(1000):
        obs, r, term, trunc, _ = _env.step(pol.act(obs))
        total += r
        if total > best + 1e-9:
            best, since = total, 0
        else:
            since += 1
        if term or trunc or since > PATIENCE:
            break
    return total


def _job(job):
    return run_episode(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.0, help="total training budget")
    ap.add_argument("--max-gens", type=int, default=10**9)
    ap.add_argument("--popsize", type=int, default=20)
    ap.add_argument("--tracks", type=int, default=3, help="tracks per candidate per generation")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import cma
    state_path, log_path, best_path = HERE / "state.pkl", HERE / "train_log.csv", HERE / "best_params.npy"
    if state_path.exists():
        st = pickle.load(open(state_path, "rb"))
        es, gen, elapsed, best_val = st["es"], st["gen"], st["elapsed"], st["best_val"]
        print(f"Resuming at generation {gen}, {elapsed/3600:.2f} h already used")
    else:
        rng = np.random.default_rng(args.seed)
        x0 = rng.normal(0, 0.3, N_PARAMS)
        es = cma.CMAEvolutionStrategy(x0, args.sigma, {"popsize": args.popsize, "seed": args.seed, "verbose": -9})
        gen, elapsed, best_val = 0, 0.0, -1e9
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["gen", "train_hours", "gen_best", "gen_mean", "val_mean", "best_val"])

    budget = args.hours * 3600
    with Pool(args.workers) as pool:
        while elapsed < budget and gen < args.max_gens:
            t0 = time.time()
            X = es.ask()
            seeds = [1000 + gen * args.tracks + k for k in range(args.tracks)]
            res = pool.map(_job, [(x, s) for x in X for s in seeds], chunksize=1)
            scores = np.array(res).reshape(len(X), len(seeds)).mean(axis=1)
            es.tell(X, list(-scores))
            val_mean = ""
            if gen % args.val_every == 0:
                v = float(np.mean(pool.map(_job, [(es.result.xfavorite, s) for s in VAL_SEEDS])))
                val_mean = f"{v:.2f}"
                if v > best_val:
                    best_val = v
                    np.save(best_path, es.result.xfavorite)
            elapsed += time.time() - t0
            gen += 1
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([gen, f"{elapsed/3600:.4f}", f"{scores.max():.2f}", f"{scores.mean():.2f}", val_mean, f"{best_val:.2f}"])
            tmp = state_path.with_suffix(".tmp")
            pickle.dump({"es": es, "gen": gen, "elapsed": elapsed, "best_val": best_val}, open(tmp, "wb"))
            os.replace(tmp, state_path)
            print(f"gen {gen:4d}  best {scores.max():7.1f}  mean {scores.mean():7.1f}  val {val_mean:>7}  "
                  f"best_val {best_val:7.1f}  {elapsed/3600:.2f} h", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
