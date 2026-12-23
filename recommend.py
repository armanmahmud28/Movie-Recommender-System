"""Get 10 movie recommendations from the command line.

Usage:  python recommend.py "Toy Story"     movies similar to a title
        python recommend.py --user 1000     predicted favourites of a MovieLens user
        python recommend.py                 asks for titles until you press Enter
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))

from data_loader import PROCESSED_DIR, load_processed
from item_based_recommender import (MODEL_PATH, ItemBasedRecommender,
                                    find_movies, recommend_by_title, suggest_titles)
from matrix_factorization import MF_MODEL_PATH, MatrixFactorization
from preprocessing import build_rating_matrix


def is_up_to_date(model_path):
    """A saved model can be used if it exists and is newer than the data."""
    data_path = PROCESSED_DIR / "ratings.parquet"
    return model_path.exists() and model_path.stat().st_mtime > data_path.stat().st_mtime


def get_item_model(ratings):
    if is_up_to_date(MODEL_PATH):
        return ItemBasedRecommender.load()
    print("Training the item-based model. This is only needed once and may take a minute or two...")
    matrix, _, movie_ids = build_rating_matrix(ratings)
    model = ItemBasedRecommender().fit(matrix, movie_ids)
    model.save()
    return model


def get_factor_model(ratings):
    if is_up_to_date(MF_MODEL_PATH):
        return MatrixFactorization.load()
    print("Training matrix factorization. This is only needed once and may take a few minutes...")
    model = MatrixFactorization().fit(*build_rating_matrix(ratings))
    model.save()
    return model


def show_similar_movies(query, model, movies):
    movie, recommendations = recommend_by_title(query, model, movies)
    if movie is None:
        print(f'\nNo movie found for "{query}".')
        suggestions = suggest_titles(query, movies)
        if suggestions:
            print("Did you mean:", "; ".join(suggestions))
        return

    print(f"\nBecause you like {movie['title']}:\n")
    for rank, row in recommendations.iterrows():
        print(f"{rank:>3}. {row['title']}  (similarity {row['similarity']:.2f})")

    titles = find_movies(query, movies)["title"]
    others = titles[titles != movie["title"]].unique()[:3]
    if len(others):
        print("\nOther matches (type the title and year to use one):", "; ".join(others))


def show_user_recommendations(user_id, ratings, movies):
    seen = ratings[ratings["userId"] == user_id].merge(movies, on="movieId")
    if seen.empty:
        sys.exit(f"User {user_id} is not in the dataset.")
    model = get_factor_model(ratings)
    recommendations = model.recommend_for_user(user_id, seen["movieId"]).merge(movies, on="movieId")

    print(f"\nUser {user_id} rated {len(seen)} movies. Some favourites:")
    for title in seen.nlargest(5, "rating")["title"]:
        print(f"   - {title}")
    print("\nRecommended:\n")
    for rank, row in enumerate(recommendations.itertuples(), start=1):
        print(f"{rank:>3}. {row.title}  (predicted rating {row.predicted_rating:.1f})")


def main():
    parser = argparse.ArgumentParser(description="Movie recommendations from MovieLens ratings")
    parser.add_argument("title", nargs="*", help="a movie title")
    parser.add_argument("--user", type=int, help="a MovieLens user ID")
    args = parser.parse_args()

    # Some titles contain letters that older Windows consoles cannot display.
    sys.stdout.reconfigure(errors="replace")
    try:
        ratings, movies = load_processed()
    except FileNotFoundError:
        sys.exit("Processed data not found. Run: python src/preprocessing.py")

    if args.user is not None:
        show_user_recommendations(args.user, ratings, movies)
        return

    model = get_item_model(ratings)
    if args.title:
        show_similar_movies(" ".join(args.title), model, movies)
        return
    while query := input("\nMovie title (Enter to quit): ").strip():
        show_similar_movies(query, model, movies)


if __name__ == "__main__":
    main()
