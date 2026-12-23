"""Split ratings and measure prediction errors."""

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
