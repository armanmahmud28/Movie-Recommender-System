"""Load the MovieLens 20M CSV files with memory-friendly data types."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "visualizations"

# pandas uses 64-bit numbers by default. IDs fit easily in 32 bits and ratings
# only go from 0.5 to 5.0, so 32-bit types halve the memory of 20M rows.
RATING_DTYPES = {"userId": "int32", "movieId": "int32", "rating": "float32"}


def load_ratings(path=RAW_DIR / "rating.csv"):
    """Load userId, movieId and rating.

    The timestamp column is skipped: our models do not use it, and storing
    20 million date strings would need far more memory than the other columns.
    """
    return pd.read_csv(path, usecols=list(RATING_DTYPES), dtype=RATING_DTYPES)


def load_movies(path=RAW_DIR / "movie.csv"):
    """Load movieId, title and genres."""
    return pd.read_csv(path, dtype={"movieId": "int32"})


def load_processed():
    """Load the cleaned ratings and movies created by preprocessing.py."""
    ratings = pd.read_parquet(PROCESSED_DIR / "ratings.parquet")
    movies = pd.read_parquet(PROCESSED_DIR / "movies.parquet")
    return ratings, movies


def find_positions(sorted_ids, wanted_ids):
    """Convert IDs into row or column positions, checking that they exist."""
    wanted_ids = np.asarray(wanted_ids)
    positions = np.minimum(np.searchsorted(sorted_ids, wanted_ids), len(sorted_ids) - 1)
    if not np.array_equal(sorted_ids[positions], wanted_ids):
        raise KeyError("Some IDs are not in the model")
    return positions
