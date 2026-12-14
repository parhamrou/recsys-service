"""The contract every recommender implements, so evaluation and serving don't depend on a concrete model."""

from typing import Protocol

import pandas as pd


class RecommenderInterface(Protocol):
    def fit(self, train: pd.DataFrame) -> None:
        """Learns from interactions with columns user_id, movie_id and timestamp."""
        ...

    def recommend(self, user_id: int, k: int) -> list[int]:
        """Returns up to `k` movie ids for `user_id`, best first, excluding movies the user already saw in training."""
        ...
