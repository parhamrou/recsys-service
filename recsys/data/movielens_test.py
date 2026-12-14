import pathlib

import absl.testing.absltest

from recsys.data import movielens


class MovielensTest(absl.testing.absltest.TestCase):
    def test_load_ratings(self) -> None:
        path = pathlib.Path(self.create_tempfile(content="1::1193::5::978300760\n2::661::3::978302109\n").full_path)

        ratings = movielens.load_ratings(path)

        self.assertEqual(list(ratings.columns), ["user_id", "movie_id", "rating", "timestamp"])
        self.assertEqual(len(ratings), 2)
        self.assertEqual(ratings.iloc[0].tolist(), [1, 1193, 5, 978300760])

    def test_load_movies_reads_latin1_and_splits_genres(self) -> None:
        line = "4973::Amélie (2001)::Comedy|Romance\n"
        path = pathlib.Path(self.create_tempfile(content=line.encode("latin-1"), mode="wb").full_path)

        movies = movielens.load_movies(path)

        self.assertEqual(movies.loc[0, "title"], "Amélie (2001)")
        self.assertEqual(movies.loc[0, "genres"], ["Comedy", "Romance"])


if __name__ == "__main__":
    absl.testing.absltest.main()
