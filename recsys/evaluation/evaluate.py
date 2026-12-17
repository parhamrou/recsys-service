"""Scores a fitted recommender offline: check its top-k for each user against what they rated next."""

import pandas as pd

from recsys.evaluation import metrics
from recsys.models import recommender


def evaluate_per_user(model: recommender.RecommenderInterface, test: pd.DataFrame, k: int) -> pd.DataFrame:
    """Returns one row per test user with `recall@k` and `ndcg@k`; `model` must already be fitted."""
    rows = []
    for user_id, relevant in test.groupby("user_id")["movie_id"].agg(set).items():
        recommended = model.recommend(user_id, k)
        rows.append(
            {
                "user_id": user_id,
                f"recall@{k}": metrics.recall_at_k(recommended, relevant, k),
                f"ndcg@{k}": metrics.ndcg_at_k(recommended, relevant, k),
            }
        )
    return pd.DataFrame(rows, columns=["user_id", f"recall@{k}", f"ndcg@{k}"])


def evaluate(model: recommender.RecommenderInterface, test: pd.DataFrame, k: int) -> dict[str, float]:
    """Averages recall@k and NDCG@k over the users in `test`; `model` must already be fitted."""
    per_user = evaluate_per_user(model, test, k)
    return {
        f"recall@{k}": float(per_user[f"recall@{k}"].mean()),
        f"ndcg@{k}": float(per_user[f"ndcg@{k}"].mean()),
        "users": len(per_user),
    }
