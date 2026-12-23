"""Get 10 movie recommendations from the command line.

Usage:  python recommend.py "Toy Story"
        python recommend.py              (asks for titles until you press Enter)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))

from data_loader import PROCESSED_DIR, load_processed
from item_based_recommender import (MODEL_PATH, ItemBasedRecommender,
                                    find_movies, recommend_by_title, suggest_titles)
from preprocessing import build_rating_matrix


def get_model(ratings):
    """Load the saved model, or train it if it is missing or older than the data."""
    data_path = PROCESSED_DIR / "ratings.parquet"
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_mtime > data_path.stat().st_mtime:
        return ItemBasedRecommender.load()
    print("Training the model. This is only needed once and may take a minute or two...")
    matrix, _, movie_ids = build_rating_matrix(ratings)
    model = ItemBasedRecommender().fit(matrix, movie_ids)
    model.save()
    return model


def show_recommendations(query, model, movies):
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


def main():
    # Some titles contain letters that older Windows consoles cannot display.
    sys.stdout.reconfigure(errors="replace")
    try:
        ratings, movies = load_processed()
    except FileNotFoundError:
        sys.exit("Processed data not found. Run: python src/preprocessing.py")
    model = get_model(ratings)

    if len(sys.argv) > 1:
        show_recommendations(" ".join(sys.argv[1:]), model, movies)
        return
    while query := input("\nMovie title (Enter to quit): ").strip():
        show_recommendations(query, model, movies)


if __name__ == "__main__":
    main()
