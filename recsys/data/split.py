"""Splits interactions into train and test by time, so evaluation never uses a user's future to predict their past."""

import math

import pandas as pd


def split_by_time(ratings: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Puts each user's latest `test_fraction` of interactions (at least one) into test and the rest into train.

    Ratings with the same timestamp are ordered by movie_id so the split is deterministic.
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    ordered = ratings.sort_values(["user_id", "timestamp", "movie_id"], kind="stable")
    by_user = ordered.groupby("user_id")
    position = by_user.cumcount()  # 0 for each user's oldest rating.
    count = by_user["movie_id"].transform("size")
    test_size = count.map(lambda n: max(1, math.floor(n * test_fraction)))
    is_test = position >= count - test_size
    return ordered[~is_test].reset_index(drop=True), ordered[is_test].reset_index(drop=True)
