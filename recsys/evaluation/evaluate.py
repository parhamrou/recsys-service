"""Scores a fitted recommender offline: check its top-k for each user against what they rated next."""

import pandas as pd

from recsys.evaluation import metrics
from recsys.models import recommender


def evaluate(model: recommender.RecommenderInterface, test: pd.DataFrame, k: int) -> dict[str, float]:
    """Averages recall@k and NDCG@k over the users in `test`; `model` must already be fitted."""
    recalls, ndcgs = [], []
    for user_id, relevant in test.groupby("user_id")["movie_id"].agg(set).items():
        recommended = model.recommend(user_id, k)
        recalls.append(metrics.recall_at_k(recommended, relevant, k))
        ndcgs.append(metrics.ndcg_at_k(recommended, relevant, k))
    return {f"recall@{k}": sum(recalls) / len(recalls), f"ndcg@{k}": sum(ndcgs) / len(ndcgs), "users": len(recalls)}
