"""Recommends the movies most users interacted with: the baseline every real model has to beat."""

import pandas as pd


class PopularityModel:
    """Ranks movies by how many training users interacted with them; the same list for everyone, minus what they saw."""

    def __init__(self) -> None:
        self._ranked_movie_ids: list[int] = []
        self._seen_by_user: dict[int, set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        counts = train.groupby("movie_id").size()  # Index sorted by movie_id, so ties stay in movie_id order below.
        self._ranked_movie_ids = counts.sort_values(ascending=False, kind="stable").index.tolist()
        self._seen_by_user = train.groupby("user_id")["movie_id"].agg(set).to_dict()

    def recommend(self, user_id: int, k: int) -> list[int]:
        seen = self._seen_by_user.get(user_id, set())  # Unknown users get the global top-k.
        recommendations = []
        for movie_id in self._ranked_movie_ids:
            if movie_id not in seen:
                recommendations.append(movie_id)
                if len(recommendations) == k:
                    break
        return recommendations
