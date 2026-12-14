"""Fits one model on each user's past ratings and logs its recall@k and NDCG@k on their later ratings."""

import pathlib
import time

import absl.app
import absl.flags
import absl.logging

import recsys.data.split
from recsys.data import movielens
from recsys.evaluation import evaluate
from recsys.models import als, popularity, recommender

data_dir = absl.flags.DEFINE_string(name="data_dir", default="data/ml-1m", help="Folder with the MovieLens 1M files.")
top_k = absl.flags.DEFINE_integer(name="top_k", default=10, help="Length of each recommendation list.")
model_name = absl.flags.DEFINE_enum(
    name="model", default="popularity", enum_values=["popularity", "als"], help="Model to score."
)


def main(argv: list[str]) -> None:
    """Loads MovieLens, splits by time, fits the chosen model and logs its scores."""
    del argv  # Unused.
    ratings = movielens.load_ratings(pathlib.Path(data_dir.value) / "ratings.dat")
    train, test = recsys.data.split.split_by_time(ratings)
    model: recommender.RecommenderInterface = (
        als.AlsModel() if model_name.value == "als" else popularity.PopularityModel()
    )
    started = time.perf_counter()
    model.fit(train)
    absl.logging.info("%s: fit in %.1fs", model_name.value, time.perf_counter() - started)
    absl.logging.info("%s: %s", model_name.value, evaluate.evaluate(model, test, top_k.value))


if __name__ == "__main__":
    absl.app.run(main)
