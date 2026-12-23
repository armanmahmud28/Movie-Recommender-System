# Movie Recommender System

A machine learning project that recommends movies using 20 million ratings from real users.
Type a movie title and get 10 movies you might also enjoy.

It is a student project inspired by the recommendations on Netflix and Spotify. The two
recommendation models are written from scratch with NumPy, pandas and SciPy, and the notebooks
explain each step.

```text
> python recommend.py "Toy Story"

Because you like Toy Story (1995):

  1. Toy Story 2 (1999)  (similarity 0.37)
  2. Monsters, Inc. (2001)  (similarity 0.23)
  3. Finding Nemo (2003)  (similarity 0.21)
  ...
```

## Objectives

- Explore a large, real dataset and prepare it for machine learning.
- Build item-based collaborative filtering and matrix factorization without a recommendation library.
- Compare both models fairly on ratings they have never seen.
- Understand why accurate rating predictions do not always give good recommendations.

## Results

Both models were trained on 90% of the ratings and tested on the remaining 1,982,207.
Precision@10 is the share of top-10 recommendations that a user rated 4 stars or more in the
hidden ratings, measured for 10,000 users and choosing from movies with at least 1,000 ratings.

| Model | RMSE (lower is better) | MAE (lower is better) | Precision@10 (higher is better) |
|---|---:|---:|---:|
| Overall average (baseline) | 1.051 | 0.841 | - |
| User and movie biases (baseline) | 0.857 | 0.658 | - |
| Most popular movies (baseline) | - | - | 6.9% |
| Item-based filtering | 0.822 | 0.623 | **10.0%** |
| Matrix factorization | **0.786** | **0.596** | 3.2% |

![Top-10 quality of each model](results/visualizations/top10_quality.png)

**There is no single winner.** Matrix factorization predicts star ratings more accurately, but
item-based filtering puts more movies the user is known to like in the top 10. Much of the
difference comes from how the lists are sorted: when item-based filtering is also sorted by
predicted stars, its precision falls to 0.3%.

Precision is probably underestimated, because a good recommendation that the user never rated
counts as a miss. All numbers are in [model_comparison.csv](results/model_comparison.csv).

## Dataset

[MovieLens 20M](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset) by GroupLens
contains ratings from 0.5 to 5 stars, collected between 1995 and 2015.

| | Raw data | After filtering |
|---|---:|---:|
| Ratings | 20,000,263 | 19,844,131 |
| Users | 138,493 | 138,286 |
| Rated movies | 26,744 | 10,524 |

Movies with fewer than 50 ratings and users with fewer than 20 are removed, because results
based on very few ratings are unreliable. This keeps 99.2% of the ratings.

Ratings are concentrated on a few movies: 10% of the movies receive 86% of all ratings.

![Share of ratings held by the most popular movies](results/visualizations/popularity_long_tail.png)

## How it works

### Sparse user-movie matrix

Rows are users, columns are movies and values are ratings. Only 1.36% of the cells contain a
rating, so a sparse matrix stores just those. It needs 0.16 GB instead of 5.82 GB.

### Item-based collaborative filtering

Two movies are similar if the same people liked both. Each user's average rating is subtracted
first, so strict and generous raters can be compared, and then movies are compared with cosine
similarity. No genre or plot information is used.

![Movies most similar to Toy Story](results/visualizations/toy_story_recommendations.png)

### Matrix factorization

Every user and movie is described by 20 numbers learned from the ratings, called latent factors.

```text
predicted rating = overall average + user bias + movie bias + (user vector · movie vector)
```

The vectors are trained with Alternating Least Squares (ALS): keep the movies fixed and solve
for the users, then swap, and repeat. The map below compresses the learned movie vectors into
two dimensions. The model never saw genres or descriptions.

![Map of movies based on learned factors](results/visualizations/movie_map.png)

## Machine learning concepts

- Collaborative filtering and sparse matrices
- Mean-centered (adjusted) cosine similarity and nearest neighbours
- Latent factors, biases, ALS and ridge regression
- Regularization and overfitting
- Training, validation and test splits, and baselines
- RMSE, MAE and Precision@10

## Technologies

Python, pandas, NumPy, SciPy (sparse matrices), scikit-learn (cosine similarity checks and PCA),
Matplotlib, Seaborn and Jupyter Notebook.

## Project structure

```text
Movie-Recommender-System/
├── data/
│   ├── raw/                        Original CSV files (not tracked by Git)
│   └── processed/                  Cleaned data and trained models (not tracked by Git)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_item_based_filtering.ipynb
│   ├── 04_matrix_factorization.ipynb
│   └── 05_model_evaluation.ipynb
├── results/
│   ├── visualizations/             Charts created by the notebooks
│   └── model_comparison.csv
├── src/
│   ├── data_loader.py              Loads the data
│   ├── preprocessing.py            Cleans the data and builds the rating matrix
│   ├── item_based_recommender.py   Item-based model and title search
│   ├── matrix_factorization.py     Matrix factorization with ALS
│   └── evaluation.py               Data split and metrics
├── recommend.py                    Command-line recommender
└── requirements.txt
```

## Installation

Developed and tested with Python 3.14 on Windows (PowerShell), on a computer with 16 GB of RAM.

```powershell
git clone https://github.com/armanmahmud28/Movie-Recommender-System.git
cd Movie-Recommender-System
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset setup

The dataset is not included in this repository because of its size.

1. Download the [MovieLens 20M dataset](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset) from Kaggle (a free account is required).
2. Extract the CSV files directly into `data/raw/`.
3. Create the cleaned data used by the models:

```powershell
.\.venv\Scripts\python.exe src\preprocessing.py
```

## Running the recommender

Find 10 movies similar to a title (item-based filtering):

```powershell
.\.venv\Scripts\python.exe recommend.py "Toy Story"
```

Recommend unseen movies to a MovieLens user (matrix factorization):

```powershell
.\.venv\Scripts\python.exe recommend.py --user 1000
```

Run `recommend.py` without a title to enter several movies in a row. The first run of each
command trains its model and saves it, so it takes longer. If a title is ambiguous, add the
year, for example `"Toy Story (1995)"`.

To read or rerun the analysis, open the notebooks in order:

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks
```

To get recommendations for your own taste, change the example ratings in section 4.10 of
[notebook 04](notebooks/04_matrix_factorization.ipynb).

## Limitations

- **Cold start:** movies with fewer than 50 ratings are not included, and the newest movies are from 2015.
- **"Similar" and "generally loved" get mixed up:** *The Shawshank Redemption* appears among the
  recommendations for *Toy Story*.
- **`--user` sorts by predicted stars**, which scored lower on Precision@10 than item-based filtering.
  It also leaves out movies with fewer than 1,000 ratings, a limit chosen by looking at example lists.
- **Random split:** the test ratings were chosen at random, not by time, so the test is easier than
  predicting future ratings.
- **Offline test only:** real users have not judged the recommendations.

## Possible improvements

- Rank matrix factorization by the chance that a user will watch and like a movie, not only by stars.
- Combine both models, and add genres or tags to help with rarely rated movies.
- Split the ratings by time for a more realistic test.
- Build a simple web page for the recommender.

## Acknowledgement

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
*ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872
