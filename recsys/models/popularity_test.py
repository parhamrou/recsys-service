import absl.testing.absltest
import pandas as pd

from recsys.models import popularity


def _interactions(rows: list[tuple[int, int]]) -> pd.DataFrame:
    """Builds a train frame from (user_id, movie_id) rows."""
    return pd.DataFrame(rows, columns=["user_id", "movie_id"])


class PopularityModelTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        # Movie 30 has 3 users, movie 20 has 2, movies 10 and 40 have 1 each.
        self.model = popularity.PopularityModel()
        self.model.fit(_interactions([(1, 30), (2, 30), (3, 30), (1, 20), (2, 20), (3, 10), (2, 40)]))

    def test_ranks_by_count_and_breaks_ties_by_movie_id(self) -> None:
        recommendations = self.model.recommend(user_id=99, k=4)

        self.assertEqual(recommendations, [30, 20, 10, 40])

    def test_excludes_movies_the_user_saw(self) -> None:
        # User 1 saw 30 and 20.
        recommendations = self.model.recommend(user_id=1, k=2)

        self.assertEqual(recommendations, [10, 40])

    def test_returns_fewer_than_k_when_catalog_runs_out(self) -> None:
        # User 2 saw 30, 20 and 40; only 10 is left.
        recommendations = self.model.recommend(user_id=2, k=5)

        self.assertEqual(recommendations, [10])


if __name__ == "__main__":
    absl.testing.absltest.main()
