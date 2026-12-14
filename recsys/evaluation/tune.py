"""Picks ALS settings on a validation split carved from train, then scores the winner on test exactly once.

Tuning on the test set would make its score optimistic: the test set has to stay unseen until the very end.
"""

import itertools
import pathlib
import time

import absl.app
import absl.flags
import absl.logging
import pandas as pd

import recsys.data.split
from recsys.data import movielens
from recsys.evaluation import evaluate
from recsys.models import als

data_dir = absl.flags.DEFINE_string(name="data_dir", default="data/ml-1m", help="Folder with the MovieLens 1M files.")
top_k = absl.flags.DEFINE_integer(name="top_k", default=10, help="Length of each recommendation list.")

# Brackets the optimum: the first grid (32-128 factors, alpha 1-40) peaked at its smallest corner.
GRID: dict[str, list[float]] = {"factors": [16, 32, 64], "regularization": [0.01, 0.1], "alpha": [0.5, 1.0, 10.0]}


def grid_search(
    train: pd.DataFrame, validation: pd.DataFrame, grid: dict[str, list[float]], k: int
) -> list[dict[str, float]]:
    """Fits ALS for every combination in `grid` and returns one row per combination, best validation NDCG first."""
    results = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        model = als.AlsModel(**params)
        started = time.perf_counter()
        model.fit(train)
        scores = evaluate.evaluate(model, validation, k)
        results.append({**params, **scores, "seconds": time.perf_counter() - started})
        absl.logging.info("%s", results[-1])
    return sorted(results, key=lambda row: row[f"ndcg@{k}"], reverse=True)


def main(argv: list[str]) -> None:
    """Tunes ALS on validation, then refits the best setting on all of train and scores it on test."""
    del argv  # Unused.
    ratings = movielens.load_ratings(pathlib.Path(data_dir.value) / "ratings.dat")
    train, test = recsys.data.split.split_by_time(ratings)
    train_inner, validation = recsys.data.split.split_by_time(train)

    results = grid_search(train_inner, validation, GRID, top_k.value)
    print(pd.DataFrame(results).drop(columns="users").round(4).to_string(index=False))

    best = {name: results[0][name] for name in GRID}
    model = als.AlsModel(**best)
    model.fit(train)
    absl.logging.info("best %s on test: %s", best, evaluate.evaluate(model, test, top_k.value))


if __name__ == "__main__":
    absl.app.run(main)
