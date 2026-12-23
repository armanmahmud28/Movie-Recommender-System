"""Clean the raw data and prepare it for the recommendation models.

Run from the project folder:  python src/preprocessing.py
"""

import numpy as np
from scipy.sparse import csr_matrix

from data_loader import PROCESSED_DIR, load_movies, load_ratings

MIN_MOVIE_RATINGS = 50
MIN_USER_RATINGS = 20


def clean_ratings(ratings):
    """Remove incomplete, invalid and repeated ratings."""
    ratings = ratings.dropna()
    ratings = ratings[ratings["rating"].between(0.5, 5.0)]
    # A user should have at most one rating per movie.
    return ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")


def clean_movies(movies):
    """Remove repeated movie IDs and split the release year from the title."""
    movies = movies.dropna(subset=["movieId", "title"])
    movies = movies.drop_duplicates(subset="movieId").copy()
    movies["title"] = movies["title"].str.strip()
    # "Toy Story (1995)" -> 1995. A few titles have no year, so Int64 allows <NA>.
    year = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    movies["year"] = year.astype("Int64")
    return movies


def filter_rare(ratings, min_movie_ratings=MIN_MOVIE_RATINGS,
                min_user_ratings=MIN_USER_RATINGS):
    """Keep movies and users that have enough ratings to learn from.

    Removing movies can push a user below the user limit (and the reverse),
    so the filter repeats until nothing more is removed.
    """
    while True:
        rows_before = len(ratings)
        movie_counts = ratings["movieId"].value_counts()
        popular = movie_counts.index[movie_counts >= min_movie_ratings]
        ratings = ratings[ratings["movieId"].isin(popular)]

        user_counts = ratings["userId"].value_counts()
        active = user_counts.index[user_counts >= min_user_ratings]
        ratings = ratings[ratings["userId"].isin(active)]

        if len(ratings) == rows_before:
            return ratings.reset_index(drop=True)


def prepare_data(ratings, movies):
    """Run every cleaning step and return the model-ready tables."""
    ratings = filter_rare(clean_ratings(ratings))
    movies = clean_movies(movies)
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])]
    # An inner merge also drops movies that have no ratings left.
    rating_counts = ratings["movieId"].value_counts().rename("rating_count").reset_index()
    movies = movies.merge(rating_counts, on="movieId").sort_values("movieId")
    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


def build_rating_matrix(ratings):
    """Build the sparse user-movie matrix (rows = users, columns = movies).

    MovieLens IDs have gaps, so they cannot be used directly as positions.
    np.unique gives each ID a position 0, 1, 2, ... in sorted order:
    user_ids[row] and movie_ids[column] turn a position back into an ID.
    """
    user_ids, rows = np.unique(ratings["userId"], return_inverse=True)
    movie_ids, columns = np.unique(ratings["movieId"], return_inverse=True)
    matrix = csr_matrix(
        (ratings["rating"].to_numpy(dtype="float32"), (rows, columns)),
        shape=(len(user_ids), len(movie_ids)),
    )
    return matrix, user_ids, movie_ids


def save_processed(ratings, movies):
    """Save as Parquet, which is smaller and faster to load than CSV."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ratings.to_parquet(PROCESSED_DIR / "ratings.parquet", index=False)
    movies.to_parquet(PROCESSED_DIR / "movies.parquet", index=False)


if __name__ == "__main__":
    ratings, movies = prepare_data(load_ratings(), load_movies())
    save_processed(ratings, movies)
    print(f"Saved {len(ratings):,} ratings from {ratings['userId'].nunique():,} "
          f"users for {len(movies):,} movies in {PROCESSED_DIR}")
