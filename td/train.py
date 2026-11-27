"""Train the n-tuple TD bot and save checkpoints along the way.

Usage:
    python3 -m td.train                                  # 4-cell network, 1,000,000 games
    python3 -m td.train --network 6                      # the paper's 6-cell network
    python3 -m td.train --games 100000 --seed 1

Writes <checkpoint dir>/ntuple_<games>.npz at each checkpoint (including an
untrained one at 0 games) and <checkpoint dir>/training_log.csv with progress.
The 4-cell network uses td/checkpoints/, the 6-cell network td/checkpoints_6/.
Training is seeded, so a run can be reproduced exactly.
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from td.ntuple import DEFAULT_NETWORK, NETWORKS, new_weights, seed_rng, train

DEFAULT_CHECKPOINTS = [0, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
CHECKPOINT_DIRS = {"4": os.path.join("td", "checkpoints"), "6": os.path.join("td", "checkpoints_6")}
CHECKPOINT_DIR = CHECKPOINT_DIRS[DEFAULT_NETWORK]


def checkpoint_path(games: int, directory: str = None, network: str = DEFAULT_NETWORK) -> str:
    return os.path.join(directory or CHECKPOINT_DIRS[network], f"ntuple_{games}.npz")


def save(weights, games, alpha, seed, network, directory):
    """Save only the weights training has touched (the rest are 0), as float32."""
    idx = np.flatnonzero(weights).astype(np.uint32)
    np.savez_compressed(checkpoint_path(games, directory, network), idx=idx, values=weights[idx].astype(np.float32),
                        size=weights.size, network=network, games=games, alpha=alpha, seed=seed)


def load_weights(path: str) -> tuple:
    """Return (weights as a flat float64 array, games trained). Reads sparse and older dense checkpoints."""
    data = np.load(path)
    if "idx" in data:
        weights = np.zeros(int(data["size"]), dtype=np.float64)
        weights[data["idx"]] = data["values"]
    else:  # older dense format: weights[tuple, entry]
        weights = np.asarray(data["weights"], dtype=np.float64).ravel()
    return weights, int(data["games"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the n-tuple TD 2048 bot.")
    parser.add_argument("--network", choices=sorted(NETWORKS), default=DEFAULT_NETWORK,
                        help="4: five 4-cell tuples; 6: the paper's network with 2x3 rectangles")
    parser.add_argument("--games", type=int, default=1_000_000)
    parser.add_argument("--alpha", type=float, default=0.0025, help="learning rate per weight")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="checkpoint directory (default depends on --network)")
    parser.add_argument("--log-every", type=int, default=10_000)
    args = parser.parse_args()

    out = args.out or CHECKPOINT_DIRS[args.network]
    os.makedirs(out, exist_ok=True)
    marks = sorted({c for c in DEFAULT_CHECKPOINTS if c <= args.games} | {args.games})
    stops = sorted(set(marks) | set(range(args.log_every, args.games, args.log_every)))

    weights = new_weights(args.network)
    seed_rng(args.seed)
    save(weights, 0, args.alpha, args.seed, args.network, out)

    log_path = os.path.join(out, "training_log.csv")
    done, start = 0, time.perf_counter()
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["games", "avg_score", "rate_2048", "rate_4096", "max_tile", "elapsed_s"])
        for stop in stops:
            if stop <= done:
                continue
            scores, tiles, _ = train(weights, stop - done, args.alpha)
            done = stop
            elapsed = time.perf_counter() - start
            writer.writerow([done, f"{scores.mean():.1f}", f"{(tiles >= 11).mean():.4f}",
                             f"{(tiles >= 12).mean():.4f}", 2 ** int(tiles.max()), f"{elapsed:.1f}"])
            f.flush()
            if done in marks:
                save(weights, done, args.alpha, args.seed, args.network, out)
            print(f"{done:>9,} games  avg score {scores.mean():>8,.0f}  reached 2048 {(tiles >= 11).mean():5.1%}"
                  f"  {elapsed:7.0f}s{'  [checkpoint]' if done in marks else ''}", flush=True)
    print(f"Done. Checkpoints in {out}")


if __name__ == "__main__":
    main()
