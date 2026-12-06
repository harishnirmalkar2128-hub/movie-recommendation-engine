from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from .model import MovieRecommenderNN
except ImportError:
    from model import MovieRecommenderNN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "implicit_model.pt"

AGE_FEATURE_COLUMNS = [
    "age_under_18",
    "age_18_24",
    "age_25_34",
    "age_35_44",
    "age_45_49",
    "age_50_55",
    "age_56_plus",
]
BATCH_SIZE = 4096
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_artifacts() -> dict[str, Any]:
    """Load the trained model, ID mappings, and feature metadata."""
    required_paths = [
        MODEL_PATH,
        DATA_DIR / "train.csv",
        DATA_DIR / "movies_meta.csv",
        DATA_DIR / "user_id_to_index.json",
        DATA_DIR / "movie_id_to_index.json",
    ]
    missing_paths = [path for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Required recommender files were not found: "
            + ", ".join(str(path) for path in missing_paths)
        )

    train = pd.read_csv(DATA_DIR / "train.csv")
    movies_meta = pd.read_csv(DATA_DIR / "movies_meta.csv")

    required_train_columns = {"user_id", "user_idx", "movie_idx"}
    missing_train_columns = required_train_columns.difference(train.columns)
    if missing_train_columns:
        raise ValueError(
            "train.csv is missing required columns: "
            + ", ".join(sorted(missing_train_columns))
        )

    required_movie_columns = {"movie_id", "movie_idx", "title"}
    missing_movie_columns = required_movie_columns.difference(movies_meta.columns)
    if missing_movie_columns:
        raise ValueError(
            "movies_meta.csv is missing required columns: "
            + ", ".join(sorted(missing_movie_columns))
        )

    age_columns = [
        column for column in AGE_FEATURE_COLUMNS
        if column in train.columns
    ]
    if not age_columns:
        raise ValueError(
            "train.csv has no age bucket features. Expected columns such as "
            "'age_under_18' and 'age_18_24'."
        )

    genre_columns = [
        column for column in movies_meta.columns
        if column.startswith("genre_")
    ]
    if not genre_columns:
        raise ValueError("movies_meta.csv has no genre_* feature columns.")

    if train[["user_idx", "movie_idx"]].isna().any().any():
        raise ValueError("train.csv contains missing user_idx or movie_idx values.")
    if movies_meta["movie_idx"].isna().any():
        raise ValueError("movies_meta.csv contains missing movie_idx values.")
    if movies_meta["movie_idx"].duplicated().any():
        raise ValueError("movies_meta.csv contains duplicate movie_idx values.")

    train["user_id"] = train["user_id"].astype(int)
    train["user_idx"] = train["user_idx"].astype(int)
    train["movie_idx"] = train["movie_idx"].astype(int)
    movies_meta["movie_id"] = movies_meta["movie_id"].astype(int)
    movies_meta["movie_idx"] = movies_meta["movie_idx"].astype(int)

    with (DATA_DIR / "user_id_to_index.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        user_id_to_index = json.load(file)

    with (DATA_DIR / "movie_id_to_index.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        movie_id_to_index = json.load(file)

    user_indices = [int(index) for index in user_id_to_index.values()]
    movie_indices = [int(index) for index in movie_id_to_index.values()]
    if not user_indices or not movie_indices:
        raise ValueError("The user and movie ID mapping files must not be empty.")

    num_users = max(user_indices) + 1
    num_movies = max(movie_indices) + 1

    age_features_by_user = np.zeros(
        (num_users, len(age_columns)),
        dtype=np.float32,
    )
    user_features = train[["user_idx", *age_columns]].drop_duplicates()

    if user_features["user_idx"].duplicated().any():
        raise ValueError("A user has inconsistent age bucket features in train.csv.")

    user_indices_in_train = user_features["user_idx"].to_numpy(dtype=np.int64)
    if (
        (user_indices_in_train < 0).any()
        or (user_indices_in_train >= num_users).any()
    ):
        raise ValueError("train.csv contains user_idx values outside the mapping range.")

    age_features_by_user[user_indices_in_train] = user_features[
        age_columns
    ].fillna(0).to_numpy(dtype=np.float32)

    genre_features_by_movie = np.zeros(
        (num_movies, len(genre_columns)),
        dtype=np.float32,
    )
    movie_indices_in_meta = movies_meta["movie_idx"].to_numpy(dtype=np.int64)
    if (
        (movie_indices_in_meta < 0).any()
        or (movie_indices_in_meta >= num_movies).any()
    ):
        raise ValueError(
            "movies_meta.csv contains movie_idx values outside the mapping range."
        )

    genre_features_by_movie[movie_indices_in_meta] = movies_meta[
        genre_columns
    ].fillna(0).to_numpy(dtype=np.float32)

    model = MovieRecommenderNN(
        num_users=num_users,
        num_movies=num_movies,
        num_age_features=len(age_columns),
        num_genre_features=len(genre_columns),
        embedding_dim=32,
        mode="implicit",
    ).to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    # With no age information for a new user, use the average training-user
    # age-bucket vector rather than an all-zero vector.
    average_age_features = user_features[age_columns].fillna(0).mean().to_numpy(
        dtype=np.float32
    )

    movies_meta = movies_meta.copy()
    movies_meta["title"] = movies_meta["title"].fillna("Unknown title")

    def format_genres(row: pd.Series) -> str:
        genres = [
            column[len("genre_"):]
            for column in genre_columns
            if column != "genre_unknown" and int(row[column]) == 1
        ]
        return ", ".join(genres) if genres else "Unknown"

    movies_meta["genres"] = movies_meta.apply(format_genres, axis=1)

    return {
        "model": model,
        "train": train,
        "movies_meta": movies_meta,
        "user_id_to_index": {
            str(raw_id): int(index)
            for raw_id, index in user_id_to_index.items()
        },
        "movie_id_to_index": {
            str(raw_id): int(index)
            for raw_id, index in movie_id_to_index.items()
        },
        "age_features_by_user": age_features_by_user,
        "genre_features_by_movie": genre_features_by_movie,
        "average_age_features": average_age_features,
    }


def validate_n(n: int) -> None:
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive integer.")


def score_candidates(
    model: MovieRecommenderNN,
    user_vector: torch.Tensor,
    movie_indices: np.ndarray,
    age_vector: np.ndarray,
    genre_features_by_movie: np.ndarray,
) -> np.ndarray:
    """Score candidate movies with a supplied user embedding vector."""
    model.eval()
    scores = []

    with torch.no_grad():
        for start in range(0, len(movie_indices), BATCH_SIZE):
            batch_movie_indices = np.asarray(
                movie_indices[start:start + BATCH_SIZE],
                dtype=np.int64,
            )
            batch_size = len(batch_movie_indices)

            movie_tensor = torch.from_numpy(batch_movie_indices).to(DEVICE)
            movie_vectors = model.movie_embedding(movie_tensor)

            user_vectors = user_vector.reshape(1, -1).expand(batch_size, -1)
            age_vectors = torch.from_numpy(
                np.repeat(age_vector.reshape(1, -1), batch_size, axis=0)
            ).to(DEVICE)
            genre_vectors = torch.from_numpy(
                genre_features_by_movie[batch_movie_indices]
            ).to(DEVICE)

            combined = torch.cat(
                [user_vectors, movie_vectors, age_vectors, genre_vectors],
                dim=1,
            )
            logits = model.mlp(combined).squeeze(1)
            scores.append(torch.sigmoid(logits).cpu().numpy())

    if not scores:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(scores)


def build_recommendation_frame(
    movies_meta: pd.DataFrame,
    movie_indices: np.ndarray,
    scores: np.ndarray,
    n: int,
) -> pd.DataFrame:
    result = movies_meta.loc[
        movies_meta["movie_idx"].isin(movie_indices),
        ["movie_id", "movie_idx", "title", "genres"],
    ].copy()

    score_by_movie = {
        int(movie_idx): float(score)
        for movie_idx, score in zip(movie_indices, scores)
    }
    result["score"] = result["movie_idx"].map(score_by_movie)
    return (
        result.sort_values(
            ["score", "movie_idx"],
            ascending=[False, True],
            kind="mergesort",
        )
        .head(n)
        .reset_index(drop=True)
    )


def get_top_n_recommendations(user_id: int, n: int = 10) -> pd.DataFrame:
    """
    Recommend unseen movies for a known user.

    Args:
        user_id: Raw MovieLens user ID, not the internal user_idx.
        n: Number of recommendations to return.

    Returns:
        DataFrame with movie_id, movie_idx, title, genres, and score.
    """
    validate_n(n)
    artifacts = load_artifacts()

    user_idx = artifacts["user_id_to_index"].get(str(user_id))
    if user_idx is None:
        raise ValueError(f"Unknown raw MovieLens user_id: {user_id}")

    train = artifacts["train"]
    watched = set(
        train.loc[train["user_idx"] == user_idx, "movie_idx"].astype(int)
    )
    movies_meta = artifacts["movies_meta"]
    candidates = movies_meta.loc[
        ~movies_meta["movie_idx"].isin(watched)
    ].copy()

    if candidates.empty:
        return pd.DataFrame(
            columns=["movie_id", "movie_idx", "title", "genres", "score"]
        )

    model = artifacts["model"]
    with torch.no_grad():
        user_tensor = torch.tensor([user_idx], dtype=torch.long, device=DEVICE)
        user_vector = model.user_embedding(user_tensor).squeeze(0)

    age_vector = artifacts["age_features_by_user"][user_idx]
    candidate_indices = candidates["movie_idx"].to_numpy(dtype=np.int64)
    scores = score_candidates(
        model=model,
        user_vector=user_vector,
        movie_indices=candidate_indices,
        age_vector=age_vector,
        genre_features_by_movie=artifacts["genre_features_by_movie"],
    )

    return build_recommendation_frame(
        movies_meta=movies_meta,
        movie_indices=candidate_indices,
        scores=scores,
        n=n,
    )


def recommend_for_new_user(
    favorite_movie_ids: list[int],
    n: int = 10,
) -> pd.DataFrame:
    """
    Recommend movies for a new user based on exactly five raw MovieLens movie IDs.

    The mean of the five learned movie embeddings is used as a temporary user
    preference vector. The returned score is the model's sigmoid match score.
    """
    validate_n(n)

    if len(favorite_movie_ids) != 5:
        raise ValueError(
            "Provide exactly five favorite raw MovieLens movie IDs."
        )
    if len(set(favorite_movie_ids)) != 5:
        raise ValueError("Favorite movie IDs must be distinct.")

    artifacts = load_artifacts()
    movie_id_to_index = artifacts["movie_id_to_index"]

    favorite_indices = []
    for raw_movie_id in favorite_movie_ids:
        movie_idx = movie_id_to_index.get(str(raw_movie_id))
        if movie_idx is None:
            raise ValueError(
                f"Unknown raw MovieLens movie_id: {raw_movie_id}"
            )
        favorite_indices.append(movie_idx)

    model = artifacts["model"]
    favorite_tensor = torch.tensor(
        favorite_indices,
        dtype=torch.long,
        device=DEVICE,
    )
    with torch.no_grad():
        favorite_embeddings = model.movie_embedding(favorite_tensor)
        temporary_user_vector = favorite_embeddings.mean(dim=0)

    favorite_index_set = set(favorite_indices)
    movies_meta = artifacts["movies_meta"]
    candidates = movies_meta.loc[
        ~movies_meta["movie_idx"].isin(favorite_index_set)
    ].copy()

    if candidates.empty:
        return pd.DataFrame(
            columns=["movie_id", "movie_idx", "title", "genres", "score"]
        )

    candidate_indices = candidates["movie_idx"].to_numpy(dtype=np.int64)
    scores = score_candidates(
        model=model,
        user_vector=temporary_user_vector,
        movie_indices=candidate_indices,
        age_vector=artifacts["average_age_features"],
        genre_features_by_movie=artifacts["genre_features_by_movie"],
    )

    return build_recommendation_frame(
        movies_meta=movies_meta,
        movie_indices=candidate_indices,
        scores=scores,
        n=n,
    )


if __name__ == "__main__":
    artifacts = load_artifacts()

    example_user_id = int(artifacts["train"].iloc[0]["user_id"])
    print(f"Recommendations for existing user {example_user_id}:")
    print(get_top_n_recommendations(example_user_id, n=10).to_string(index=False))

    example_favorite_ids = (
        artifacts["movies_meta"]
        .sort_values("movie_id")["movie_id"]
        .head(5)
        .astype(int)
        .tolist()
    )
    print(f"\nRecommendations for new user with favorites {example_favorite_ids}:")
    print(
        recommend_for_new_user(example_favorite_ids, n=10).to_string(index=False)
    )