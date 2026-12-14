import absl.testing.absltest

from recsys.serving import loadtest


class LoadtestTest(absl.testing.absltest.TestCase):
    def test_percentiles(self) -> None:
        # 1..100 ms: the median sits between 50 and 51, and one slow outlier only moves the tail.
        latencies = [float(ms) for ms in range(1, 100)] + [1000.0]

        stats = loadtest.percentiles(latencies)

        self.assertAlmostEqual(stats["p50"], 50.5)
        self.assertAlmostEqual(stats["p95"], 95.05)
        self.assertGreater(stats["p99"], 99)
        self.assertAlmostEqual(stats["mean"], (sum(range(1, 100)) + 1000) / 100)

    def test_percentiles_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            loadtest.percentiles([])


if __name__ == "__main__":
    absl.testing.absltest.main()
