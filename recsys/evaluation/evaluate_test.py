import absl.testing.absltest
import pandas as pd

from recsys.evaluation import evaluate
from recsys.models import popularity


class EvaluateTest(absl.testing.absltest.TestCase):
    def test_averages_metrics_over_test_users(self) -> None:
        # Users 1 and 2 saw 20 (the most popular), so both get 10 next; user 1 watches it, user 2 watches 30.
        train = pd.DataFrame({"user_id": [1, 2, 3, 3], "movie_id": [20, 20, 10, 30]})
        test = pd.DataFrame({"user_id": [1, 2], "movie_id": [10, 30]})
        model = popularity.PopularityModel()
        model.fit(train)

        scores = evaluate.evaluate(model, test, k=1)

        self.assertEqual(scores["users"], 2)
        self.assertAlmostEqual(scores["recall@1"], 0.5)
        self.assertAlmostEqual(scores["ndcg@1"], 0.5)

    def test_per_user_scores_have_one_aligned_row_per_test_user(self) -> None:
        train = pd.DataFrame({"user_id": [1, 2, 3, 3], "movie_id": [20, 20, 10, 30]})
        test = pd.DataFrame({"user_id": [2, 1], "movie_id": [30, 10]})
        model = popularity.PopularityModel()
        model.fit(train)

        per_user = evaluate.evaluate_per_user(model, test, k=1)

        self.assertEqual(per_user["user_id"].tolist(), [1, 2])
        self.assertEqual(per_user["recall@1"].tolist(), [1.0, 0.0])
        self.assertEqual(per_user["ndcg@1"].tolist(), [1.0, 0.0])


if __name__ == "__main__":
    absl.testing.absltest.main()
