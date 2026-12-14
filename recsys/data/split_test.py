import absl.testing.absltest
import pandas as pd

import recsys.data.split


def _ratings(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    """Builds a ratings frame from (user_id, movie_id, timestamp) rows; the rating value is irrelevant here."""
    frame = pd.DataFrame(rows, columns=["user_id", "movie_id", "timestamp"])
    frame["rating"] = 5
    return frame


class SplitTest(absl.testing.absltest.TestCase):
    def test_latest_interactions_go_to_test(self) -> None:
        # User 1 has 5 ratings (1 to test), user 2 has 10 given out of order (2 to test).
        rows = [(1, movie, t) for movie, t in zip(range(10, 15), [50, 10, 40, 20, 30])]
        rows += [(2, movie, t) for movie, t in zip(range(20, 30), range(100, 0, -10))]

        train, test = recsys.data.split.split_by_time(_ratings(rows), test_fraction=0.2)

        self.assertEqual(test[test.user_id == 1].movie_id.tolist(), [10])
        self.assertEqual(test[test.user_id == 2].movie_id.tolist(), [21, 20])
        self.assertLen(train, 12)

    def test_user_with_few_ratings_still_gets_one_test_item(self) -> None:
        # 2 ratings, and 2 * 0.2 rounds down to 0.
        ratings = _ratings([(1, 10, 1), (1, 11, 2)])

        train, test = recsys.data.split.split_by_time(ratings, test_fraction=0.2)

        self.assertEqual(train.movie_id.tolist(), [10])
        self.assertEqual(test.movie_id.tolist(), [11])

    def test_same_timestamp_is_ordered_by_movie_id(self) -> None:
        # All 5 ratings share one timestamp, as when a user rates a batch of movies in one second.
        ratings = _ratings([(1, movie, 7) for movie in [14, 11, 13, 10, 12]])

        _, test = recsys.data.split.split_by_time(ratings, test_fraction=0.2)

        self.assertEqual(test.movie_id.tolist(), [14])

    def test_rejects_fraction_outside_zero_one(self) -> None:
        with self.assertRaises(ValueError):
            recsys.data.split.split_by_time(_ratings([(1, 10, 1)]), test_fraction=1.0)


if __name__ == "__main__":
    absl.testing.absltest.main()
