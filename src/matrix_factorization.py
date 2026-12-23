"""Matrix factorization trained with Alternating Least Squares (ALS).

predicted rating = global mean + user bias + movie bias + (user vector . movie vector)

- Biases describe how generous a user is and how well liked a movie is.
- The two short vectors of "latent factors" describe how well they match.
"""

import numpy as np
import pandas as pd

from data_loader import PROCESSED_DIR

MF_MODEL_PATH = PROCESSED_DIR / "matrix_factorization.npz"
SAVED_FIELDS = ["user_ids", "movie_ids", "rating_counts", "global_mean",
                "user_bias", "movie_bias", "user_factors", "movie_factors"]


def solve_factors(residuals, fixed_factors, regularization):
    """Find the best vector for every row while the other side stays fixed.

    With the movie vectors V fixed, one user's best vector p is an ordinary
    ridge regression with an exact solution:

        (V'V + regularization * n * I) p = V'r

    where r holds that user's n ratings. Empty cells are never used.
    """
    n_factors = fixed_factors.shape[1]
    factors = np.zeros((residuals.shape[0], n_factors), dtype="float32")
    identity = np.eye(n_factors, dtype="float32")

    for row in range(residuals.shape[0]):
        start, stop = residuals.indptr[row], residuals.indptr[row + 1]
        if start == stop:
            continue  # no ratings: keep a zero vector, so only biases are used
        V = fixed_factors[residuals.indices[start:stop]]
        r = residuals.data[start:stop]
        A = V.T @ V + regularization * (stop - start) * identity
        factors[row] = np.linalg.solve(A, V.T @ r)
    return factors


class MatrixFactorization:
    def __init__(self, n_factors=20, regularization=0.05, n_iterations=10,
                 bias_regularization=10, random_state=42):
        self.n_factors = n_factors
        self.regularization = regularization
        self.n_iterations = n_iterations
        self.bias_regularization = bias_regularization
        self.random_state = random_state

    def fit(self, matrix, user_ids, movie_ids, after_iteration=None):
        """Train on a sparse user-movie matrix.

        after_iteration(iteration, model) is called after every round, for
        example to record the validation error.
        """
        self.user_ids = np.asarray(user_ids)
        self.movie_ids = np.asarray(movie_ids)
        self.rating_counts = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self._fit_biases(matrix)

        # The vectors only need to explain what the biases cannot.
        by_user = matrix.copy()
        rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
        by_user.data = (matrix.data - self.global_mean - self.user_bias[rows]
                        - self.movie_bias[matrix.indices]).astype("float32")
        by_movie = by_user.T.tocsr()

        # Start from small random movie vectors, then take turns improving.
        rng = np.random.default_rng(self.random_state)
        self.movie_factors = rng.normal(0, 0.1, (matrix.shape[1], self.n_factors)).astype("float32")
        for iteration in range(1, self.n_iterations + 1):
            self.user_factors = solve_factors(by_user, self.movie_factors, self.regularization)
            self.movie_factors = solve_factors(by_movie, self.user_factors, self.regularization)
            if after_iteration is not None:
                after_iteration(iteration, self)
        return self

    def _fit_biases(self, matrix):
        """Estimate user and movie biases.

        Adding bias_regularization to the count pulls the bias of users and
        movies with few ratings towards 0.
        """
        n_users, n_movies = matrix.shape
        user_counts = np.diff(matrix.indptr)
        rows = np.repeat(np.arange(n_users), user_counts)
        columns = matrix.indices

        self.global_mean = float(matrix.data.mean(dtype="float64"))
        self.user_bias = np.zeros(n_users, dtype="float32")
        self.movie_bias = np.zeros(n_movies, dtype="float32")
        centered = matrix.data - self.global_mean
        for _ in range(5):
            total = np.bincount(columns, centered - self.user_bias[rows], n_movies)
            self.movie_bias = (total / (self.rating_counts + self.bias_regularization)).astype("float32")
            total = np.bincount(rows, centered - self.movie_bias[columns], n_users)
            self.user_bias = (total / (user_counts + self.bias_regularization)).astype("float32")

    def predict(self, user_ids, movie_ids, use_factors=True):
        """Predict one rating per (user, movie) pair. IDs must be in the training data."""
        users = find_positions(self.user_ids, user_ids)
        movies = find_positions(self.movie_ids, movie_ids)
        scores = self.global_mean + self.user_bias[users] + self.movie_bias[movies]
        if use_factors:
            scores = scores + np.einsum("ij,ij->i", self.user_factors[users], self.movie_factors[movies])
        return np.clip(scores, 0.5, 5.0)

    def recommend_for_user(self, user_id, seen_movie_ids, n=10, min_ratings=1000):
        """Return the unseen movies with the highest predicted ratings."""
        user = find_positions(self.user_ids, [user_id])[0]
        return self._rank_movies(self.user_bias[user], self.user_factors[user],
                                 seen_movie_ids, n, min_ratings)

    def recommend_for_new_user(self, rated_movies, n=10, min_ratings=1000):
        """Recommend for someone outside the dataset from {movieId: rating}.

        The movie vectors stay as they are, so only this user's bias and
        vector are calculated. This is the same step as in training.
        """
        movies = find_positions(self.movie_ids, list(rated_movies))
        residuals = np.array(list(rated_movies.values())) - self.global_mean - self.movie_bias[movies]
        bias = residuals.sum() / (len(movies) + self.bias_regularization)

        V = self.movie_factors[movies]
        A = V.T @ V + self.regularization * len(movies) * np.eye(self.n_factors)
        factors = np.linalg.solve(A, V.T @ (residuals - bias))
        return self._rank_movies(bias, factors, list(rated_movies), n, min_ratings)

    def _rank_movies(self, bias, factors, seen_movie_ids, n, min_ratings):
        scores = self.global_mean + bias + self.movie_bias + self.movie_factors @ factors
        # Skip seen movies. Also skip movies with few ratings: their vectors are
        # noisy, so they would fill the list with unreliable extreme predictions.
        allowed = (self.rating_counts >= min_ratings) & ~np.isin(self.movie_ids, seen_movie_ids)
        scores = np.where(allowed, scores, -np.inf)
        best = np.argsort(-scores)[:n]
        best = best[np.isfinite(scores[best])]
        return pd.DataFrame({
            "movieId": self.movie_ids[best],
            "predicted_rating": np.clip(scores[best], 0.5, 5.0),
        })

    def save(self, path=MF_MODEL_PATH):
        settings = {name: getattr(self, name) for name in
                    ["n_factors", "regularization", "n_iterations", "bias_regularization"]}
        np.savez(path, **settings, **{name: getattr(self, name) for name in SAVED_FIELDS})

    @classmethod
    def load(cls, path=MF_MODEL_PATH):
        with np.load(path) as saved:
            model = cls(int(saved["n_factors"]), float(saved["regularization"]),
                        int(saved["n_iterations"]), float(saved["bias_regularization"]))
            for name in SAVED_FIELDS:
                setattr(model, name, saved[name])
        model.global_mean = float(model.global_mean)
        return model


def find_positions(sorted_ids, wanted_ids):
    """Convert IDs into row or column positions, checking that they exist."""
    wanted_ids = np.asarray(wanted_ids)
    positions = np.minimum(np.searchsorted(sorted_ids, wanted_ids), len(sorted_ids) - 1)
    if not np.array_equal(sorted_ids[positions], wanted_ids):
        raise KeyError("Some IDs are not in the model")
    return positions
