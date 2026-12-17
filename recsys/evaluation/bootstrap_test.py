import absl.testing.absltest
import numpy as np

from recsys.evaluation import bootstrap


class BootstrapLiftTest(absl.testing.absltest.TestCase):
    def test_all_positive_lift_has_positive_interval_and_zero_p_value(self) -> None:
        interval = bootstrap.bootstrap_lift([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], samples=200, seed=1)

        self.assertAlmostEqual(interval.mean, 1.0)
        self.assertAlmostEqual(interval.ci_low, 1.0)
        self.assertAlmostEqual(interval.ci_high, 1.0)
        self.assertEqual(interval.p_value, 0.0)
        self.assertEqual((interval.samples, interval.users), (200, 3))

    def test_negative_lift_has_negative_interval_and_one_p_value(self) -> None:
        interval = bootstrap.bootstrap_lift([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], samples=200, seed=1)

        self.assertAlmostEqual(interval.mean, -0.5)
        self.assertAlmostEqual(interval.ci_low, -0.5)
        self.assertAlmostEqual(interval.ci_high, -0.5)
        self.assertEqual(interval.p_value, 1.0)

    def test_interval_is_reproducible_and_brackets_the_mean(self) -> None:
        baseline = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5]
        model = [0.2, 0.8, 1.0, 0.4, 0.5, 1.0, 0.1, 0.7]

        first = bootstrap.bootstrap_lift(baseline, model, samples=500, seed=7, chunk_size=50)
        second = bootstrap.bootstrap_lift(baseline, model, samples=500, seed=7, chunk_size=500)

        self.assertEqual(first, second)
        self.assertLessEqual(first.ci_low, first.mean)
        self.assertGreaterEqual(first.ci_high, first.mean)
        self.assertGreaterEqual(first.p_value, 0.0)
        self.assertLessEqual(first.p_value, 1.0)

    def test_paired_scores_ignore_shared_user_offset(self) -> None:
        # A constant shift added to both models leaves every paired difference unchanged, so the lift and its CI
        # must not change either; an unpaired comparison would widen the interval.
        baseline = np.array([0.0, 0.1, 0.2, 0.3])
        model = np.array([0.1, 0.2, 0.1, 0.5])
        shifted_baseline = baseline + 10.0
        shifted_model = model + 10.0

        original = bootstrap.bootstrap_lift(baseline, model, samples=300, seed=3)
        shifted = bootstrap.bootstrap_lift(shifted_baseline, shifted_model, samples=300, seed=3)

        self.assertAlmostEqual(original.mean, shifted.mean)
        self.assertAlmostEqual(original.ci_low, shifted.ci_low)
        self.assertAlmostEqual(original.ci_high, shifted.ci_high)
        self.assertEqual(original.p_value, shifted.p_value)

    def test_zero_difference_interval_contains_zero(self) -> None:
        scores = np.array([0.0, 0.5, 1.0, 0.25, 0.75])
        interval = bootstrap.bootstrap_lift(scores, scores, samples=300, seed=2)

        self.assertEqual(interval.mean, 0.0)
        self.assertEqual((interval.ci_low, interval.ci_high), (0.0, 0.0))
        self.assertEqual(interval.p_value, 1.0)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            bootstrap.bootstrap_lift([0.0], [0.0, 1.0])
        with self.assertRaises(ValueError):
            bootstrap.bootstrap_lift([], [])
        with self.assertRaises(ValueError):
            bootstrap.bootstrap_lift([0.0], [1.0], samples=0)
        with self.assertRaises(ValueError):
            bootstrap.bootstrap_lift([0.0], [1.0], chunk_size=0)


if __name__ == "__main__":
    absl.testing.absltest.main()
