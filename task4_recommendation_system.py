"""
TASK 4: RECOMMENDATION SYSTEM
CodSoft AI Internship Project
Author: Akshay Raj

Implements:
  A) Collaborative Filtering  — user-based (cosine similarity)
  B) Content-Based Filtering  — TF-IDF on genres/tags
  C) Hybrid approach          — weighted blend of both

Dataset: MovieLens ml-latest-small  (or any ratings CSV)
  ratings.csv  → userId, movieId, rating, timestamp
  movies.csv   → movieId, title, genres

"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


# Fix UnicodeEncodeError on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ─────────────────────────────────────────────
#  Config / Paths
# ─────────────────────────────────────────────

RATINGS_FILE = "ml-latest-small/ratings.csv"
MOVIES_FILE  = "ml-latest-small/movies.csv"
TOP_N        = 10


# ─────────────────────────────────────────────
#  Data Loading
# ─────────────────────────────────────────────

def load_data():
    if not os.path.exists(RATINGS_FILE) or not os.path.exists(MOVIES_FILE):
        print("  ℹ️  Dataset not found. Generating synthetic demo data...")
        return _generate_demo_data()

    ratings = pd.read_csv(RATINGS_FILE)
    movies  = pd.read_csv(MOVIES_FILE)
    return ratings, movies


def _generate_demo_data():
    """Create a small synthetic dataset for demonstration."""
    np.random.seed(42)
    n_users, n_movies = 50, 30

    movie_data = {
        "movieId": range(1, n_movies + 1),
        "title": [
            "The Shawshank Redemption", "The Godfather", "The Dark Knight",
            "Pulp Fiction", "Forrest Gump", "Inception", "The Matrix",
            "Interstellar", "Goodfellas", "Fight Club",
            "The Silence of the Lambs", "Schindler's List", "The Lord of the Rings",
            "Star Wars", "Jurassic Park", "Titanic", "Avatar", "Gladiator",
            "Braveheart", "The Lion King", "Toy Story", "Finding Nemo",
            "Up", "WALL-E", "Inside Out", "Coco", "Soul", "Turning Red",
            "Encanto", "Brave"
        ],
        "genres": [
            "Drama", "Crime|Drama", "Action|Crime|Drama",
            "Crime|Drama", "Drama|Romance", "Action|Sci-Fi|Thriller", "Action|Sci-Fi",
            "Sci-Fi|Thriller", "Crime|Drama", "Drama|Thriller",
            "Crime|Drama|Thriller", "Drama|History|War", "Adventure|Fantasy",
            "Action|Adventure|Sci-Fi", "Action|Adventure|Sci-Fi", "Drama|Romance",
            "Action|Adventure|Sci-Fi", "Action|Adventure|Drama",
            "Action|Drama|War", "Animation|Adventure|Drama",
            "Animation|Adventure|Comedy", "Animation|Adventure|Comedy",
            "Animation|Adventure|Drama", "Animation|Sci-Fi", "Animation|Drama",
            "Animation|Adventure|Music", "Animation|Drama|Music",
            "Animation|Comedy", "Animation|Family|Music", "Animation|Adventure"
        ]
    }
    movies = pd.DataFrame(movie_data)

    rows = []
    for user_id in range(1, n_users + 1):
        watched = np.random.choice(n_movies, size=np.random.randint(5, 20), replace=False)
        for movie_id in watched:
            rating = round(np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.20, 0.40, 0.25]), 1)
            rows.append({"userId": user_id, "movieId": movie_id + 1, "rating": rating})
    ratings = pd.DataFrame(rows)

    return ratings, movies


# ─────────────────────────────────────────────
#  A. Collaborative Filtering (User-Based)
# ─────────────────────────────────────────────

class CollaborativeFilter:
    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        self.movies = movies
        # Build user-item matrix
        self.matrix = ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        ).fillna(0)
        # User similarity matrix
        self.sim = cosine_similarity(self.matrix)
        self.sim_df = pd.DataFrame(
            self.sim, index=self.matrix.index, columns=self.matrix.index
        )

    def recommend(self, user_id: int, n: int = TOP_N) -> pd.DataFrame:
        if user_id not in self.matrix.index:
            print(f"  ⚠️  User {user_id} not found.")
            return pd.DataFrame()

        # Top-k similar users (excluding self)
        similar_users = (
            self.sim_df[user_id]
            .drop(user_id)
            .sort_values(ascending=False)
            .head(10)
        )

        # Weighted average of their ratings
        weighted_sum = np.zeros(self.matrix.shape[1])
        sim_sum      = np.zeros(self.matrix.shape[1])

        for other_user, sim_score in similar_users.items():
            weighted_sum += sim_score * self.matrix.loc[other_user].values
            sim_sum      += np.abs(sim_score)

        predicted = np.divide(weighted_sum, sim_sum, where=sim_sum != 0)

        # Exclude already-watched movies
        watched_ids = set(self.matrix.columns[self.matrix.loc[user_id] > 0])
        scores = pd.Series(predicted, index=self.matrix.columns)
        scores = scores.drop(index=list(watched_ids), errors="ignore")
        top_ids = scores.nlargest(n).index

        return self.movies[self.movies["movieId"].isin(top_ids)][["movieId", "title", "genres"]]


# ─────────────────────────────────────────────
#  B. Content-Based Filtering
# ─────────────────────────────────────────────

class ContentBasedFilter:
    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.copy().reset_index(drop=True)
        tfidf = TfidfVectorizer(token_pattern=r"[^|]+")
        tfidf_matrix = tfidf.fit_transform(self.movies["genres"].fillna(""))
        self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        self.idx_map = pd.Series(self.movies.index, index=self.movies["title"])

    def recommend(self, title: str, n: int = TOP_N) -> pd.DataFrame:
        title = title.strip()
        if title not in self.idx_map:
            # fuzzy match
            matches = [t for t in self.idx_map.index if title.lower() in t.lower()]
            if not matches:
                print(f"  ⚠️  '{title}' not found in dataset.")
                return pd.DataFrame()
            title = matches[0]
            print(f"  ℹ️  Matched to: '{title}'")

        idx   = self.idx_map[title]
        scores = list(enumerate(self.cosine_sim[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1: n + 1]
        movie_indices = [i for i, _ in scores]
        return self.movies.iloc[movie_indices][["movieId", "title", "genres"]]


# ─────────────────────────────────────────────
#  C. Hybrid Recommender
# ─────────────────────────────────────────────

class HybridRecommender:
    def __init__(self, ratings, movies, cf_weight=0.6, cb_weight=0.4):
        self.cf = CollaborativeFilter(ratings, movies)
        self.cb = ContentBasedFilter(movies)
        self.movies = movies
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight

    def recommend(self, user_id: int, liked_movie: str, n: int = TOP_N) -> pd.DataFrame:
        cf_recs = self.cf.recommend(user_id, n * 2)
        cb_recs = self.cb.recommend(liked_movie, n * 2)

        cf_ids = set(cf_recs["movieId"].tolist())
        cb_ids = set(cb_recs["movieId"].tolist())

        # Union with weighted scoring
        all_ids = cf_ids | cb_ids
        scores = {}
        for mid in all_ids:
            score = 0
            if mid in cf_ids:
                score += self.cf_weight * (len(cf_ids) - list(cf_ids).index(mid))
            if mid in cb_ids:
                score += self.cb_weight * (len(cb_ids) - list(cb_ids).index(mid))
            scores[mid] = score

        top_ids = sorted(scores, key=scores.get, reverse=True)[:n]
        return self.movies[self.movies["movieId"].isin(top_ids)][["movieId", "title", "genres"]]


# ─────────────────────────────────────────────
#  Display Helper
# ─────────────────────────────────────────────

def display_recommendations(df: pd.DataFrame, title: str):
    print(f"\n  {'─' * 50}")
    print(f"  🎬  {title}")
    print(f"  {'─' * 50}")
    if df.empty:
        print("  No recommendations found.")
        return
    for i, row in enumerate(df.itertuples(), 1):
        print(f"  {i:>2}. {row.title:<35}  [{row.genres}]")
    print()


# ─────────────────────────────────────────────
#  Main Demo
# ─────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("       🎬  Movie Recommendation System  🎬")
    print("=" * 55)

    ratings, movies = load_data()
    print(f"  Loaded {len(ratings)} ratings for {len(movies)} movies "
          f"from {ratings['userId'].nunique()} users.\n")

    # ── A. Collaborative Filtering
    cf = CollaborativeFilter(ratings, movies)
    cf_recs = cf.recommend(user_id=1)
    display_recommendations(cf_recs, "Collaborative Filtering — Top picks for User 1")

    # ── B. Content-Based Filtering
    cb = ContentBasedFilter(movies)
    cb_recs = cb.recommend("Inception")
    display_recommendations(cb_recs, "Content-Based — Similar to 'Inception'")

    # ── C. Hybrid
    hybrid = HybridRecommender(ratings, movies)
    h_recs = hybrid.recommend(user_id=1, liked_movie="Inception")
    display_recommendations(h_recs, "Hybrid — Personalised picks for User 1 (liked: Inception)")

    # ── Interactive
    print("  ─── Try it yourself! ───")
    try:
        uid = int(input("  Enter user ID (1-50): "))
        movie = input("  Enter a movie you like: ").strip()
        recs = hybrid.recommend(uid, movie)
        display_recommendations(recs, f"Your personalised recommendations")
    except (ValueError, KeyboardInterrupt):
        print("  Skipping interactive mode.")


if __name__ == "__main__":
    main()
