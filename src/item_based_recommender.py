"""Item-based collaborative filtering with cosine similarity.

Idea: two movies are similar if the same users liked (or disliked) both.
"""

import difflib

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from data_loader import PROCESSED_DIR, find_positions

MODEL_PATH = PROCESSED_DIR / "item_similarity.npz"


def center_by_user(matrix):
    """Subtract each user's average rating from that user's ratings.

    A positive value then means "liked it more than usual". Empty cells stay
    empty, and count as 0 = "no opinion" in the cosine calculation.
    """
    ratings_per_user = np.diff(matrix.indptr)
    user_means = np.asarray(matrix.sum(axis=1)).ravel() / ratings_per_user
    centered = matrix.copy()
    centered.data -= np.repeat(user_means, ratings_per_user).astype("float32")
    return centered, user_means


class ItemBasedRecommender:
    def __init__(self, n_neighbors=100):
        self.n_neighbors = n_neighbors

    def fit(self, matrix, movie_ids, user_ids=None, batch_size=500):
        """Find the most similar movies for every movie.

        Cosine similarity = dot product / (length of A x length of B).
        If every column is first scaled to length 1, the dot product alone
        is the cosine similarity. user_ids is only needed for predict() and
        score_movies(), which look up individual users.
        """
        self.user_ids = user_ids
        self.movie_ids = np.asarray(movie_ids)
        n_movies = len(self.movie_ids)
        k = min(self.n_neighbors, n_movies - 1)

        centered, self.user_means = center_by_user(matrix)
        self.centered = centered
        lengths = np.sqrt(np.asarray(centered.multiply(centered).sum(axis=0)).ravel())
        lengths[lengths == 0] = 1  # avoid dividing by zero
        scaled = (centered @ diags(1 / lengths.astype("float32"))).tocsr()
        movie_rows = scaled.T.tocsr()

        self.neighbors = np.zeros((n_movies, k), dtype="int32")
        self.similarities = np.zeros((n_movies, k), dtype="float32")

        # The full movie-movie table is large, so we compute it in batches and
        # keep only the k best neighbours of each movie.
        for start in range(0, n_movies, batch_size):
            stop = min(start + batch_size, n_movies)
            batch = (movie_rows[start:stop] @ scaled).toarray()
            rows = np.arange(stop - start)
            batch[rows, rows + start] = -np.inf  # a movie is not its own neighbour

            best = np.argpartition(-batch, k - 1, axis=1)[:, :k]
            scores = np.take_along_axis(batch, best, axis=1)
            order = np.argsort(-scores, axis=1)
            self.neighbors[start:stop] = np.take_along_axis(best, order, axis=1)
            self.similarities[start:stop] = np.take_along_axis(scores, order, axis=1)
        return self

    def similar_movies(self, movie_id, n=10):
        """Return the n movies most similar to movie_id."""
        position = np.searchsorted(self.movie_ids, movie_id)
        if position == len(self.movie_ids) or self.movie_ids[position] != movie_id:
            raise KeyError(f"Movie ID {movie_id} is not in the model")
        return pd.DataFrame({
            "movieId": self.movie_ids[self.neighbors[position, :n]],
            "similarity": self.similarities[position, :n],
        })

    def neighbor_matrix(self, k):
        """Put the k best similarities of each movie in a sparse movie-movie matrix."""
        n_movies = len(self.movie_ids)
        similarities = np.maximum(self.similarities[:, :k], 0)  # ignore opposites
        row_starts = np.arange(n_movies + 1) * similarities.shape[1]
        return csr_matrix((similarities.ravel(), self.neighbors[:, :k].ravel(), row_starts),
                          shape=(n_movies, n_movies))

    def predict(self, user_ids, movie_ids, k=100, batch_size=20_000):
        """Predict one rating per (user, movie) pair.

        Prediction = user's average + weighted average of how far above or
        below that average the user rated the most similar movies. Similar
        movies get more weight. Needs a model trained in this session.
        """
        users = find_positions(self.user_ids, user_ids)
        movies = find_positions(self.movie_ids, movie_ids)
        neighbors = self.neighbor_matrix(k)
        was_rated = self.centered.copy()
        was_rated.data = np.ones_like(was_rated.data)

        predictions = self.user_means[users].astype("float64")
        for start in range(0, len(users), batch_size):
            batch = slice(start, start + batch_size)
            weights = neighbors[movies[batch]]
            total = weights.multiply(self.centered[users[batch]]).sum(axis=1)
            total_weight = weights.multiply(was_rated[users[batch]]).sum(axis=1)
            total, total_weight = np.asarray(total).ravel(), np.asarray(total_weight).ravel()
            # Without any rated neighbour, the user's average is the best guess.
            predictions[batch] += np.divide(total, total_weight, where=total_weight > 0,
                                            out=np.zeros(len(total), dtype="float64"))
        return np.clip(predictions, 0.5, 5.0)

    def score_movies(self, user_ids, k=100):
        """Score every movie for each user, for ranking (not a star rating).

        A movie scores high if it is similar to many movies the user liked.
        """
        users = find_positions(self.user_ids, user_ids)
        return (self.centered[users] @ self.neighbor_matrix(k).T).toarray()

    def save(self, path=MODEL_PATH):
        np.savez(path, movie_ids=self.movie_ids, neighbors=self.neighbors,
                 similarities=self.similarities)

    @classmethod
    def load(cls, path=MODEL_PATH):
        with np.load(path) as saved:
            model = cls(n_neighbors=saved["neighbors"].shape[1])
            model.movie_ids = saved["movie_ids"]
            model.neighbors = saved["neighbors"]
            model.similarities = saved["similarities"]
        return model


def simplify_titles(titles):
    """Make titles easier to match: "Matrix, The (1999)" -> "the matrix"."""
    titles = titles.str.lower().str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
    titles = titles.str.replace(r"^(.*), (the|a|an)\b", r"\2 \1", regex=True)
    titles = titles.str.replace(r"[^\w\s]", "", regex=True)
    return titles.str.replace(r"\s+", " ", regex=True).str.strip()


def find_movies(query, movies):
    """Return the movies matching a typed title, best match first.

    Exact titles come before partial matches. If several movies match, the one
    with the most ratings comes first. A year such as "(1995)" is respected.
    """
    query = pd.Series([query.strip()])
    year = query.str.extract(r"\((\d{4})\)\s*$")[0].iloc[0]
    if pd.notna(year):
        movies = movies[movies["year"] == int(year)]

    text = simplify_titles(query).iloc[0]
    if not text:
        return movies.iloc[0:0]
    titles = simplify_titles(movies["title"])
    matches = movies[titles == text]
    if matches.empty:
        matches = movies[titles.str.contains(text, regex=False)]
    return matches.sort_values("rating_count", ascending=False)


def suggest_titles(query, movies, n=3):
    """Suggest similarly spelled titles when nothing matches."""
    text = simplify_titles(pd.Series([query])).iloc[0]
    titles = simplify_titles(movies["title"])
    close = difflib.get_close_matches(text, titles.unique(), n=n, cutoff=0.6)
    return [movies.loc[titles == title, "title"].iloc[0] for title in close]


def recommend_by_title(query, model, movies, n=10):
    """Return (matched movie, recommendations), or (None, None) if not found."""
    matches = find_movies(query, movies)
    if matches.empty:
        return None, None
    movie = matches.iloc[0]
    recommendations = model.similar_movies(movie["movieId"], n).merge(movies, on="movieId")
    recommendations.index = range(1, len(recommendations) + 1)
    return movie, recommendations[["title", "genres", "similarity"]]
