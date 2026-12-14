import absl.testing.absltest
import pandas as pd

from recsys.data import interactions


class InteractionsTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        # Ids have gaps (users 7 and 42, movies 3, 50 and 1000); user 42 rated movie 50 twice.
        frame = pd.DataFrame({"user_id": [42, 7, 42, 42, 7], "movie_id": [50, 3, 1000, 50, 50]})
        self.built = interactions.build(frame)

    def test_build_maps_ids_to_sorted_positions(self) -> None:
        self.assertEqual(self.built.user_ids.tolist(), [7, 42])
        self.assertEqual(self.built.movie_ids.tolist(), [3, 50, 1000])

    def test_build_marks_each_pair_once(self) -> None:
        self.assertEqual(self.built.matrix.toarray().tolist(), [[1, 1, 0], [0, 1, 1]])

    def test_row_of(self) -> None:
        self.assertEqual(self.built.row_of(42), 1)
        self.assertIsNone(self.built.row_of(8))
        self.assertIsNone(self.built.row_of(99))


if __name__ == "__main__":
    absl.testing.absltest.main()
