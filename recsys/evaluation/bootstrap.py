"""Paired bootstrap over test users: how reliable is the lift of a model over a baseline?

Both models are scored on the same users, so each user contributes one paired difference (model - baseline). Users
are resampled with replacement; the 2.5th and 97.5th percentiles of the resampled mean lift form a 95% interval.
"""

import dataclasses
import pathlib

import absl.app
import absl.flags
import absl.logging
import numpy as np
import pandas as pd

import recsys.data.split
from recsys.data import movielens
from recsys.evaluation import evaluate
from recsys.models import als, popularity

data_dir = absl.flags.DEFINE_string(name="data_dir", default="data/ml-1m", help="Folder with the MovieLens 1M files.")
top_k = absl.flags.DEFINE_integer(name="top_k", default=10, help="Length of each recommendation list.")
samples = absl.flags.DEFINE_integer(name="samples", default=10_000, help="Number of bootstrap resamples.")
seed = absl.flags.DEFINE_integer(name="seed", default=0, help="Seed for the bootstrap resampler.")
chunk_size = absl.flags.DEFINE_integer(name="chunk_size", default=1_000, help="Resamples computed per batch.")


@dataclasses.dataclass(frozen=True)
class LiftInterval:
    """Mean paired lift of a model over a baseline, with a 95% bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    p_value: float  # Fraction of resamples where the lift is <= 0 (one-sided).
    samples: int
    users: int


def bootstrap_lift(
    baseline: np.ndarray | list[float],
    model: np.ndarray | list[float],
    samples: int = 10_000,
    seed: int = 0,
    chunk_size: int = 1_000,
) -> LiftInterval:
    """Resamples user-level paired differences with replacement and returns the mean lift and its 95% CI."""
    base = np.asarray(baseline, dtype=float)
    candidate = np.asarray(model, dtype=float)
    if base.shape != candidate.shape:
        raise ValueError(f"baseline and model must have the same length, got {base.size} and {candidate.size}")
    if base.ndim != 1 or base.size == 0:
        raise ValueError("baseline and model must be non-empty 1-D arrays")
    if samples < 1:
        raise ValueError(f"samples must be positive, got {samples}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    differences = candidate - base
    rng = np.random.default_rng(seed)
    lifts = np.empty(samples)
    for start in range(0, samples, chunk_size):
        count = min(chunk_size, samples - start)
        indices = rng.integers(0, differences.size, size=(count, differences.size))
        lifts[start : start + count] = differences[indices].mean(axis=1)
    ci_low, ci_high = np.percentile(lifts, [2.5, 97.5])
    return LiftInterval(
        mean=float(differences.mean()),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=float(np.mean(lifts <= 0.0)),
        samples=samples,
        users=differences.size,
    )


def _score_both_models(train: pd.DataFrame, test: pd.DataFrame, k: int) -> pd.DataFrame:
    """Fits popularity and tuned ALS on `train` and returns their per-user scores joined on `user_id`."""
    baseline = popularity.PopularityModel()
    baseline.fit(train)
    candidate = als.AlsModel()
    candidate.fit(train)
    baseline_scores = evaluate.evaluate_per_user(baseline, test, k)
    candidate_scores = evaluate.evaluate_per_user(candidate, test, k)
    merged = baseline_scores.merge(candidate_scores, on="user_id", suffixes=("_baseline", "_model"))
    if len(merged) != len(baseline_scores) or len(merged) != len(candidate_scores):
        raise ValueError("baseline and model scores have different test users")
    return merged


def main(argv: list[str]) -> None:
    """Loads MovieLens, fits both models, and logs paired bootstrap confidence intervals for recall@k and NDCG@k."""
    del argv  # Unused.
    ratings = movielens.load_ratings(pathlib.Path(data_dir.value) / "ratings.dat")
    train, test = recsys.data.split.split_by_time(ratings)
    merged = _score_both_models(train, test, top_k.value)
    k = top_k.value
    for metric in (f"recall@{k}", f"ndcg@{k}"):
        baseline_scores = merged[f"{metric}_baseline"].to_numpy()
        model_scores = merged[f"{metric}_model"].to_numpy()
        interval = bootstrap_lift(
            baseline_scores,
            model_scores,
            samples=samples.value,
            seed=seed.value,
            chunk_size=chunk_size.value,
        )
        absl.logging.info(
            "%s: popularity %.4f, ALS %.4f, lift %+.4f, 95%% CI [%+.4f, %+.4f], p(lift<=0)=%.4f "
            "(%d resamples, %d users)",
            metric,
            float(baseline_scores.mean()),
            float(model_scores.mean()),
            interval.mean,
            interval.ci_low,
            interval.ci_high,
            interval.p_value,
            interval.samples,
            interval.users,
        )


if __name__ == "__main__":
    absl.app.run(main)
