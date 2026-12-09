"""Create a small nonlinear conditional posterior dataset for a smoke run."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def main(path: str, rows: int, seed: int):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(rows, 3))
    mode = rng.choice([-1.0, 1.0], size=(rows, 1))
    x = np.column_stack((y[:, 0] + .35 * rng.normal(size=rows),
                         np.sin(y[:, 1]) + .25 * rng.normal(size=rows),
                         mode[:, 0] * (.5 + np.abs(y[:, 2])) + .2 * rng.normal(size=rows),
                         y[:, 0] * y[:, 1] + .3 * rng.normal(size=rows)))
    frame = pd.DataFrame(np.column_stack((x, y)),
                         columns=[f"x{i}" for i in range(4)] + [f"y{i}" for i in range(3)])
    Path(path).parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--path", default="data_cache/toy.parquet")
    parser.add_argument("--rows", type=int, default=4096); parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(); main(args.path, args.rows, args.seed)

