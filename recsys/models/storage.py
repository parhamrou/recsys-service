"""Saves fitted models to disk and loads them back, so serving doesn't retrain on every start.

Uses pickle, which runs code while loading: only load files this project wrote itself.
"""

import pathlib
import pickle

from recsys.models import recommender


def save(model: recommender.RecommenderInterface, path: pathlib.Path) -> None:
    """Writes `model` to `path`, creating missing folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(model, file)


def load(path: pathlib.Path) -> recommender.RecommenderInterface:
    """Reads a model written by `save`."""
    with path.open("rb") as file:
        return pickle.load(file)
