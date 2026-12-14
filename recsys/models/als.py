"""Implicit-feedback ALS: learns a vector per user and per movie so that their dot product predicts interaction."""

import implicit.als
import pandas as pd
import threadpoolctl

from recsys.data import interactions
from recsys.models import popularity


class AlsModel:
    """Matrix factorization with alternating least squares; users unseen in training get popularity instead."""

    def __init__(
        self, factors: int = 16, regularization: float = 0.1, alpha: float = 0.5, iterations: int = 15, seed: int = 0
    ) -> None:
        self._factors = factors
        self._regularization = regularization
        self._alpha = alpha  # An observed interaction gets confidence 1 + alpha; unobserved cells count as weak zeros.
        self._iterations = iterations
        self._seed = seed
        self._fallback = popularity.PopularityModel()
        self._als: implicit.als.AlternatingLeastSquares | None = None
        self._matrix: interactions.InteractionMatrix | None = None

    def fit(self, train: pd.DataFrame) -> None:
        self._matrix = interactions.build(train)
        self._fallback.fit(train)
        # implicit runs its own threads; a multi-threaded BLAS underneath would compete with them and slow it down.
        # It checks this when the model is created, so creation goes inside the limit too.
        with threadpoolctl.threadpool_limits(limits=1, user_api="blas"):
            self._als = implicit.als.AlternatingLeastSquares(
                factors=self._factors,
                regularization=self._regularization,
                alpha=self._alpha,
                iterations=self._iterations,
                random_state=self._seed,
            )
            self._als.fit(self._matrix.matrix, show_progress=False)

    def recommend(self, user_id: int, k: int) -> list[int]:
        if self._als is None or self._matrix is None:
            raise RuntimeError("fit must be called before recommend")
        row = self._matrix.row_of(user_id)
        if row is None:
            return self._fallback.recommend(user_id, k)
        cols, _ = self._als.recommend(row, self._matrix.matrix[row], N=k, filter_already_liked_items=True)
        return self._matrix.movie_ids[cols].tolist()
