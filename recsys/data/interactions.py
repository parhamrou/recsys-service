"""Turns an interactions table into a sparse users x movies matrix, keeping the maps between ids and matrix positions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse


@dataclass(frozen=True)
class InteractionMatrix:
    """A 0/1 users x movies matrix: cell (row, col) is 1 if that user interacted with that movie."""

    matrix: scipy.sparse.csr_matrix
    user_ids: np.ndarray  # user_ids[row] is the user_id of that row, sorted ascending.
    movie_ids: np.ndarray  # movie_ids[col] is the movie_id of that column, sorted ascending.

    def row_of(self, user_id: int) -> int | None:
        """Returns the matrix row of `user_id`, or None if the user isn't in the matrix."""
        row = int(np.searchsorted(self.user_ids, user_id))
        return row if row < len(self.user_ids) and self.user_ids[row] == user_id else None


def build(interactions: pd.DataFrame) -> InteractionMatrix:
    """Builds the matrix from a frame with user_id and movie_id columns; repeated pairs still count as one."""
    user_ids, rows = np.unique(interactions["user_id"].to_numpy(), return_inverse=True)
    movie_ids, cols = np.unique(interactions["movie_id"].to_numpy(), return_inverse=True)
    values = np.ones(len(rows), dtype=np.float32)
    matrix = scipy.sparse.csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(movie_ids)))
    matrix.data[:] = 1  # The constructor sums repeated (row, col) pairs; an interaction is yes or no.
    return InteractionMatrix(matrix=matrix, user_ids=user_ids, movie_ids=movie_ids)
