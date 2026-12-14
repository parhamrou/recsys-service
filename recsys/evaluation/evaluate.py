"""Scores a recommender offline: train on each user's past, check its top-k against what they rated next."""

import pathlib

import absl.app
import absl.flags
import absl.logging
import pandas as pd

import recsys.data.split
from recsys.data import movielens
from recsys.evaluation import metrics
from recsys.models import popularity, recommender

data_dir = absl.flags.DEFINE_string(name="data_dir", default="data/ml-1m", help="Folder with the MovieLens 1M files.")
top_k = absl.flags.DEFINE_integer(name="top_k", default=10, help="Length of each recommendation list.")


def evaluate(model: recommender.RecommenderInterface, test: pd.DataFrame, k: int) -> dict[str, float]:
    """Averages recall@k and NDCG@k over the users in `test`; `model` must already be fitted."""
    recalls, ndcgs = [], []
    for user_id, relevant in test.groupby("user_id")["movie_id"].agg(set).items():
        recommended = model.recommend(user_id, k)
        recalls.append(metrics.recall_at_k(recommended, relevant, k))
        ndcgs.append(metrics.ndcg_at_k(recommended, relevant, k))
    return {f"recall@{k}": sum(recalls) / len(recalls), f"ndcg@{k}": sum(ndcgs) / len(ndcgs), "users": len(recalls)}


def main(argv: list[str]) -> None:
    """Loads MovieLens, splits by time, fits the baseline and logs its scores."""
    del argv  # Unused.
    ratings = movielens.load_ratings(pathlib.Path(data_dir.value) / "ratings.dat")
    train, test = recsys.data.split.split_by_time(ratings)
    model = popularity.PopularityModel()
    model.fit(train)
    absl.logging.info("popularity: %s", evaluate(model, test, top_k.value))


if __name__ == "__main__":
    absl.app.run(main)
