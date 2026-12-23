# Movie Recommender System

A student machine learning project that recommends movies using ratings from
real users in the MovieLens 20M dataset.

**Status:** data exploration, preprocessing and the sparse rating matrix are complete. The recommendation models are not implemented yet.

## Planned stages

- [x] Data exploration and preprocessing
- [x] Sparse user-movie rating matrix
- [ ] Item-based collaborative filtering with cosine similarity
- [ ] Matrix factorization
- [ ] Model evaluation and comparison

## Project structure

```text
data/raw/                 Original dataset (not tracked by Git)
data/processed/           Cleaned data and saved models (not tracked by Git)
notebooks/                Step-by-step experiments and explanations
src/                      Reusable Python code
results/visualizations/   Generated charts
```

## Installation

Developed with Python 3.14 on Windows (PowerShell).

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

## What the data shows

| | Raw data | After filtering |
|---|---:|---:|
| Ratings | 20,000,263 | 19,844,131 |
| Users | 138,493 | 138,286 |
| Rated movies | 26,744 | 10,524 |

Movies with fewer than 50 ratings and users with fewer than 20 are removed, because
similarities based on very few ratings are unreliable. This keeps 99.2% of the ratings.

Only 0.54% of all possible user-movie pairs have a rating, and 10% of the movies
receive 86% of the ratings:

![Share of ratings held by the most popular movies](results/visualizations/popularity_long_tail.png)

## The user-movie matrix

Rows are users, columns are movies and values are ratings. After filtering, the matrix has
138,286 rows and 10,524 columns, and only 1.36% of its cells contain a rating. Storing
it as a SciPy sparse matrix takes 0.16 GB instead of 5.82 GB.
