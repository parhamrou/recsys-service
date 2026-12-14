import absl.testing.absltest
import pandas as pd

from recsys.models import als


class AlsModelTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        # Two taste groups: users 1-3 watch movies 10-13, users 4-6 watch movies 20-23. User 1 hasn't seen 13 yet.
        rows = [(user, movie) for user in (1, 2, 3) for movie in (10, 11, 12, 13) if (user, movie) != (1, 13)]
        rows += [(user, movie) for user in (4, 5, 6) for movie in (20, 21, 22, 23)]
        self.model = als.AlsModel(factors=2, regularization=0.01, alpha=10.0, iterations=30)
        self.model.fit(pd.DataFrame(rows, columns=["user_id", "movie_id"]))

    def test_recommends_unseen_movie_from_same_taste_group(self) -> None:
        self.assertEqual(self.model.recommend(user_id=1, k=1), [13])

    def test_never_recommends_seen_movies(self) -> None:
        self.assertNoCommonElements(self.model.recommend(user_id=1, k=5), [10, 11, 12])

    def test_unknown_user_gets_popularity(self) -> None:
        # Movies 10, 11 and 12 have 3 users each, the most; ties break by movie_id.
        self.assertEqual(self.model.recommend(user_id=99, k=2), [10, 11])

    def test_recommend_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            als.AlsModel().recommend(user_id=1, k=1)


if __name__ == "__main__":
    absl.testing.absltest.main()
