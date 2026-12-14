import absl.testing.absltest
import pandas as pd

from recsys.evaluation import tune


class TuneTest(absl.testing.absltest.TestCase):
    def test_grid_search_returns_every_combination_best_first(self) -> None:
        train = pd.DataFrame({"user_id": [1, 1, 2, 2, 3], "movie_id": [10, 11, 10, 12, 11]})
        validation = pd.DataFrame({"user_id": [1, 2, 3], "movie_id": [12, 11, 10]})
        grid = {"factors": [2, 4], "regularization": [0.01], "alpha": [1.0, 10.0]}

        results = tune.grid_search(train, validation, grid, k=2)

        self.assertLen(results, 4)
        self.assertEqual(
            {(row["factors"], row["alpha"]) for row in results}, {(2, 1.0), (2, 10.0), (4, 1.0), (4, 10.0)}
        )
        ndcgs = [row["ndcg@2"] for row in results]
        self.assertEqual(ndcgs, sorted(ndcgs, reverse=True))


if __name__ == "__main__":
    absl.testing.absltest.main()
