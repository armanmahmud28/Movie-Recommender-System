"""Split ratings, and measure prediction errors and top-10 quality."""

import numpy as np


def split_ratings(ratings, holdout_fraction=0.1, random_state=42):
    """Randomly hide some ratings so a model can be tested on them.

    The model never sees the hidden ratings during training. Testing on
    training ratings would only show how well it memorised them.
    """
    rng = np.random.default_rng(random_state)
    held_out = rng.random(len(ratings)) < holdout_fraction
    return ratings[~held_out], ratings[held_out]


def rmse(actual, predicted):
    """Root Mean Squared Error: large mistakes count extra."""
    errors = np.asarray(actual, dtype="float64") - predicted
    return float(np.sqrt(np.mean(errors ** 2)))


def mae(actual, predicted):
    """Mean Absolute Error: the average mistake, in stars."""
    return float(np.mean(np.abs(np.asarray(actual, dtype="float64") - predicted)))


def top_n_quality(score_movies, user_ids, seen, liked, allowed, n=10, batch_size=500):
    """Measure how good the top-n lists are.

    score_movies(user_ids) returns a users x movies table of scores.
    seen and liked are sparse matrices with one row per user in user_ids:
    training ratings, and test movies the user rated highly.
    allowed marks the movies that may be recommended.

    Returns precision (share of recommended movies that are known likes) and
    the number of different movies recommended to all users together.
    """
    hits = 0
    recommended = set()
    for start in range(0, len(user_ids), batch_size):
        batch = slice(start, start + batch_size)
        scores = np.array(score_movies(user_ids[batch]), dtype="float32")
        scores[:, ~allowed] = -np.inf
        scores[seen[batch].nonzero()] = -np.inf  # never recommend a seen movie
        top = np.argpartition(-scores, n, axis=1)[:, :n]
        hits += np.take_along_axis(liked[batch].toarray() > 0, top, axis=1).sum()
        recommended.update(np.unique(top))
    return hits / (n * len(user_ids)), len(recommended)
