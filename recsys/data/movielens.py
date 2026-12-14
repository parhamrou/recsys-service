"""Loads the MovieLens 1M files into DataFrames.

The `.dat` files separate fields with `::` and have no header row. `movies.dat` is Latin-1, not UTF-8.
"""

import pathlib

import pandas as pd

_SEPARATOR = "::"
_ENCODING = "latin-1"


def load_ratings(path: pathlib.Path) -> pd.DataFrame:
    """Reads `ratings.dat` into columns user_id, movie_id, rating (1-5) and timestamp (Unix seconds)."""
    return pd.read_csv(
        path,
        sep=_SEPARATOR,
        engine="python",  # The C engine only supports one-character separators.
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={"user_id": "int32", "movie_id": "int32", "rating": "int8", "timestamp": "int64"},
        encoding=_ENCODING,
    )


def load_movies(path: pathlib.Path) -> pd.DataFrame:
    """Reads `movies.dat` into columns movie_id, title and genres (a list of genre names)."""
    movies = pd.read_csv(
        path,
        sep=_SEPARATOR,
        engine="python",
        names=["movie_id", "title", "genres"],
        dtype={"movie_id": "int32", "title": "str", "genres": "str"},
        encoding=_ENCODING,
    )
    movies["genres"] = movies["genres"].str.split("|")
    return movies
