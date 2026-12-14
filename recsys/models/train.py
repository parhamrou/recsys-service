"""Fits the production model on every rating and saves it for the server.

Evaluation holds out each user's latest ratings; production has no reason to, so it trains on all of them. The
settings are the ones `recsys.evaluation.tune` picked on validation.
"""

import pathlib
import time

import absl.app
import absl.flags
import absl.logging

from recsys.data import movielens
from recsys.models import als, storage

data_dir = absl.flags.DEFINE_string(name="data_dir", default="data/ml-1m", help="Folder with the MovieLens 1M files.")
output = absl.flags.DEFINE_string(name="output", default="artifacts/als.pkl", help="Where to write the fitted model.")


def main(argv: list[str]) -> None:
    """Loads all ratings, fits ALS and saves it to `--output`."""
    del argv  # Unused.
    ratings = movielens.load_ratings(pathlib.Path(data_dir.value) / "ratings.dat")
    model = als.AlsModel()
    started = time.perf_counter()
    model.fit(ratings)
    absl.logging.info("Fitted on %d ratings in %.1fs", len(ratings), time.perf_counter() - started)

    path = pathlib.Path(output.value)
    storage.save(model, path)
    absl.logging.info("Saved %s (%.1f MB)", path, path.stat().st_size / 1e6)


if __name__ == "__main__":
    absl.app.run(main)
