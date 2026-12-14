import absl.testing.absltest

from recsys.evaluation import metrics


class MetricsTest(absl.testing.absltest.TestCase):
    def test_recall_counts_hits_against_reachable_relevant(self) -> None:
        # One hit (3) out of 2 relevant movies.
        recommended, relevant = [5, 3, 9], {3, 7}

        recall = metrics.recall_at_k(recommended, relevant, k=3)

        self.assertAlmostEqual(recall, 0.5)

    def test_recall_perfect_list_scores_one_when_relevant_exceeds_k(self) -> None:
        self.assertAlmostEqual(metrics.recall_at_k([1, 2], {1, 2, 3, 4}, k=2), 1.0)

    def test_recall_ignores_hits_after_k(self) -> None:
        self.assertAlmostEqual(metrics.recall_at_k([5, 3], {3}, k=1), 0.0)

    def test_recall_rejects_empty_relevant(self) -> None:
        with self.assertRaises(ValueError):
            metrics.recall_at_k([1], set(), k=1)

    def test_ndcg_hit_at_rank_two(self) -> None:
        # The hit is at rank 2 (worth 1/log2(3)); the ideal list has both relevant movies at ranks 1 and 2.
        recommended, relevant = [5, 3, 9], {3, 7}

        ndcg = metrics.ndcg_at_k(recommended, relevant, k=3)

        expected = (1 / 1.5849625) / (1 + 1 / 1.5849625)  # log2(3) = 1.585, so 0.631 / 1.631 = 0.387.
        self.assertAlmostEqual(ndcg, expected, places=6)

    def test_ndcg_same_hit_higher_rank_scores_higher(self) -> None:
        top = metrics.ndcg_at_k([3, 5, 9], {3}, k=3)
        bottom = metrics.ndcg_at_k([5, 9, 3], {3}, k=3)
        self.assertAlmostEqual(top, 1.0)
        self.assertLess(bottom, top)


if __name__ == "__main__":
    absl.testing.absltest.main()
