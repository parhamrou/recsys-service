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


if __name__ == "__main__":
    absl.testing.absltest.main()
