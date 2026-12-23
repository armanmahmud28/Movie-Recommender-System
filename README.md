# Movie Recommender System

A student machine learning project that recommends movies using ratings from
real users in the MovieLens 20M dataset.

**Status:** project setup complete. The recommendation models are not implemented yet.

## Planned stages

- [ ] Data exploration and preprocessing
- [ ] Sparse user-movie rating matrix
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

1. Download the [MovieLens 20M dataset](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset) from Kaggle (a free account is required).
2. Extract the CSV files directly into `data/raw/`.

The dataset is not included in this repository because of its size.
