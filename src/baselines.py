from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
K = 10
BAYESIAN_PRIOR_STRENGTH = 10.0


def load_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file was not found: {path}")

    frame = pd.read_csv(path)
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    return frame


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def evaluate_ranking(
    test: pd.DataFrame,
    train: pd.DataFrame,
    catalog: pd.DataFrame,
    scores: pd.DataFrame,
    k: int,
) -> tuple[float, float]:
    """Compute macro-averaged HR@k and NDCG@k across test users."""
    score_order = scores.sort_values(
        ["score", "movie_idx"],
        ascending=[False, True],
        kind="mergesort",
    )

    seen_by_user = train.groupby("user_idx")["movie_idx"].apply(set).to_dict()
    relevant_by_user = test.groupby("user_idx")["movie_idx"].apply(set)

    hits = []
    ndcgs = []

    for user_idx, relevant_movies in relevant_by_user.items():
        seen_movies = seen_by_user.get(user_idx, set())

        recommendations = score_order.loc[
            ~score_order["movie_idx"].isin(seen_movies),
            "movie_idx",
        ].head(k).tolist()

        hit = any(movie_idx in relevant_movies for movie_idx in recommendations)
        hits.append(float(hit))

        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, movie_idx in enumerate(recommendations)
            if movie_idx in relevant_movies
        )
        ideal_relevant_count = min(k, len(relevant_movies))
        idcg = sum(
            1.0 / np.log2(rank + 2)
            for rank in range(ideal_relevant_count)
        )
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(hits)), float(np.mean(ndcgs))


def main() -> None:
    train = load_csv(
        DATA_DIR / "train.csv",
        {"user_idx", "movie_idx", "rating"},
    )
    test = load_csv(
        DATA_DIR / "test.csv",
        {"user_idx", "movie_idx", "rating"},
    )
    movies_meta = load_csv(
        DATA_DIR / "movies_meta.csv",
        {"movie_idx"},
    )

    for frame_name, frame in (("train.csv", train), ("test.csv", test)):
        if frame[["user_idx", "movie_idx", "rating"]].isna().any().any():
            raise ValueError(f"{frame_name} contains missing user, movie, or rating values.")
        frame["user_idx"] = frame["user_idx"].astype(int)
        frame["movie_idx"] = frame["movie_idx"].astype(int)
        frame["rating"] = frame["rating"].astype(float)

    if movies_meta["movie_idx"].isna().any():
        raise ValueError("movies_meta.csv contains missing movie_idx values.")
    movies_meta["movie_idx"] = movies_meta["movie_idx"].astype(int)

    if movies_meta["movie_idx"].duplicated().any():
        raise ValueError("movies_meta.csv contains duplicate movie_idx values.")
    if train.empty or test.empty:
        raise ValueError("train.csv and test.csv must both contain interactions.")

    catalog = movies_meta[["movie_idx"]].drop_duplicates().copy()
    catalog_movie_ids = set(catalog["movie_idx"])
    unknown_movies = set(test["movie_idx"]) - catalog_movie_ids
    if unknown_movies:
        raise ValueError(
            "test.csv contains movie_idx values missing from movies_meta.csv: "
            + ", ".join(map(str, sorted(unknown_movies)[:10]))
        )

    global_mean = float(train["rating"].mean())
    actual_ratings = test["rating"].to_numpy(dtype=float)

    # Popularity Ranking: rank movies by training interaction count.
    movie_counts = train.groupby("movie_idx").size().rename("rating_count")
    popularity_scores = catalog.merge(
        movie_counts,
        on="movie_idx",
        how="left",
    )
    popularity_scores["rating_count"] = popularity_scores["rating_count"].fillna(0)
    popularity_scores = popularity_scores.rename(
        columns={"rating_count": "score"}
    )

    popularity_hr, popularity_ndcg = evaluate_ranking(
        test=test,
        train=train,
        catalog=catalog,
        scores=popularity_scores,
        k=K,
    )

    # A ranking-only model has no rating estimate; use the training global mean
    # as its neutral prediction so it can be compared on rating RMSE.
    popularity_rmse = rmse(
        actual_ratings,
        np.full(len(test), global_mean, dtype=float),
    )

    # Average-Rating Predictor: use each movie's training mean for RMSE.
    movie_stats = (
        train.groupby("movie_idx")["rating"]
        .agg(movie_mean="mean", rating_count="count")
        .reset_index()
    )

    test_with_means = test[["movie_idx", "rating"]].merge(
        movie_stats[["movie_idx", "movie_mean"]],
        on="movie_idx",
        how="left",
        validate="many_to_one",
    )
    average_predictions = test_with_means["movie_mean"].fillna(global_mean).to_numpy()
    average_rmse = rmse(actual_ratings, average_predictions)

    # Bayesian average shrinks each movie's mean toward the global training mean.
    bayesian_scores = catalog.merge(
        movie_stats,
        on="movie_idx",
        how="left",
    )
    bayesian_scores["rating_count"] = bayesian_scores["rating_count"].fillna(0)
    bayesian_scores["movie_mean"] = bayesian_scores["movie_mean"].fillna(global_mean)
    bayesian_scores["score"] = (
        bayesian_scores["rating_count"]
        / (bayesian_scores["rating_count"] + BAYESIAN_PRIOR_STRENGTH)
        * bayesian_scores["movie_mean"]
        + BAYESIAN_PRIOR_STRENGTH
        / (bayesian_scores["rating_count"] + BAYESIAN_PRIOR_STRENGTH)
        * global_mean
    )

    average_hr, average_ndcg = evaluate_ranking(
        test=test,
        train=train,
        catalog=catalog,
        scores=bayesian_scores[["movie_idx", "score"]],
        k=K,
    )

    metrics = pd.DataFrame(
        [
            {
                "baseline": "Popularity Ranking",
                "rmse": popularity_rmse,
                "hr_at_10": popularity_hr,
                "ndcg_at_10": popularity_ndcg,
            },
            {
                "baseline": "Average-Rating Predictor",
                "rmse": average_rmse,
                "hr_at_10": average_hr,
                "ndcg_at_10": average_ndcg,
            },
        ]
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    print(f"Evaluation results (HR@{K} and NDCG@{K}):")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nMetrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()