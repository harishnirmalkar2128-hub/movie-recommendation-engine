from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MovieRecommenderNN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

EMBEDDING_DIM = 32
BATCH_SIZE = 1024
EPOCHS = 50
PATIENCE = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
NEGATIVES_PER_POSITIVE = 4
TOP_K = 10
RANDOM_SEED = 42

AGE_FEATURE_COLUMNS = [
    "age_under_18",
    "age_18_24",
    "age_25_34",
    "age_35_44",
    "age_45_49",
    "age_50_55",
    "age_56_plus",
]


def set_random_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def prepare_interactions(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    required = {"user_idx", "movie_idx", "rating"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}")
    if frame[["user_idx", "movie_idx", "rating"]].isna().any().any():
        raise ValueError(f"{name} contains missing user, movie, or rating values.")

    result = frame.copy()
    result["user_idx"] = result["user_idx"].astype(int)
    result["movie_idx"] = result["movie_idx"].astype(int)
    result["rating"] = result["rating"].astype(float)

    if (result["user_idx"] < 0).any() or (result["movie_idx"] < 0).any():
        raise ValueError(f"{name} contains negative index values.")

    return result


def build_feature_matrices(
    train: pd.DataFrame,
    movies_meta: pd.DataFrame,
    num_users: int,
    num_movies: int,
    age_columns: list[str],
    genre_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    age_features = np.zeros((num_users, len(age_columns)), dtype=np.float32)
    user_rows = train[["user_idx", *age_columns]].drop_duplicates()

    if user_rows["user_idx"].duplicated().any():
        raise ValueError("A user has inconsistent age bucket features in train.csv.")

    user_ids = user_rows["user_idx"].to_numpy(dtype=np.int64)
    if (user_ids >= num_users).any():
        raise ValueError("A user_idx is outside the configured user embedding range.")
    age_features[user_ids] = user_rows[age_columns].to_numpy(dtype=np.float32)

    genre_features = np.zeros((num_movies, len(genre_columns)), dtype=np.float32)
    movie_rows = movies_meta[["movie_idx", *genre_columns]].drop_duplicates(
        subset=["movie_idx"]
    )

    movie_ids = movie_rows["movie_idx"].to_numpy(dtype=np.int64)
    if (movie_ids < 0).any() or (movie_ids >= num_movies).any():
        raise ValueError("A movie_idx is outside the configured movie embedding range.")
    genre_features[movie_ids] = movie_rows[genre_columns].fillna(0).to_numpy(
        dtype=np.float32
    )

    return age_features, genre_features


def make_tensor_dataset(
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    labels: np.ndarray,
    age_features_by_user: np.ndarray,
    genre_features_by_movie: np.ndarray,
) -> TensorDataset:
    user_ids = np.asarray(user_ids, dtype=np.int64)
    movie_ids = np.asarray(movie_ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float32)

    if len(user_ids) != len(movie_ids) or len(user_ids) != len(labels):
        raise ValueError("User IDs, movie IDs, and labels must have equal lengths.")
    if len(user_ids) == 0:
        raise ValueError("Cannot create a dataset with no examples.")

    return TensorDataset(
        torch.from_numpy(user_ids),
        torch.from_numpy(movie_ids),
        torch.from_numpy(age_features_by_user[user_ids]),
        torch.from_numpy(genre_features_by_movie[movie_ids]),
        torch.from_numpy(labels),
    )


def build_forbidden_movies(interactions: pd.DataFrame) -> dict[int, set[int]]:
    return {
        int(user_idx): set(group["movie_idx"].astype(int).tolist())
        for user_idx, group in interactions.groupby("user_idx")
    }


def make_implicit_examples(
    positives: pd.DataFrame,
    forbidden_by_user: dict[int, set[int]],
    candidate_movie_ids: np.ndarray,
    negatives_per_positive: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair every positive with random catalog movies not in its forbidden set."""
    positive_users = positives["user_idx"].to_numpy(dtype=np.int64)
    positive_movies = positives["movie_idx"].to_numpy(dtype=np.int64)

    negative_users = np.empty(
        len(positive_users) * negatives_per_positive,
        dtype=np.int64,
    )
    negative_movies = np.empty_like(negative_users)
    candidate_cache: dict[int, np.ndarray] = {}

    offset = 0
    for user_idx in positive_users:
        user_idx = int(user_idx)
        if user_idx not in candidate_cache:
            forbidden = forbidden_by_user.get(user_idx, set())
            candidate_cache[user_idx] = np.asarray(
                [
                    movie_idx
                    for movie_idx in candidate_movie_ids
                    if int(movie_idx) not in forbidden
                ],
                dtype=np.int64,
            )

        available = candidate_cache[user_idx]
        if len(available) == 0:
            raise ValueError(
                f"No negative movie candidates are available for user_idx={user_idx}."
            )

        sampled = rng.choice(
            available,
            size=negatives_per_positive,
            replace=len(available) < negatives_per_positive,
        )
        end = offset + negatives_per_positive
        negative_users[offset:end] = user_idx
        negative_movies[offset:end] = sampled
        offset = end

    user_ids = np.concatenate([positive_users, negative_users])
    movie_ids = np.concatenate([positive_movies, negative_movies])
    labels = np.concatenate(
        [
            np.ones(len(positive_users), dtype=np.float32),
            np.zeros(len(negative_users), dtype=np.float32),
        ]
    )
    return user_ids, movie_ids, labels


def run_training_epoch(
    model: MovieRecommenderNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for user_ids, movie_ids, ages, genres, labels in loader:
        user_ids = user_ids.to(device)
        movie_ids = movie_ids.to(device)
        ages = ages.to(device)
        genres = genres.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(user_ids, movie_ids, ages, genres)
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        batch_size = len(labels)
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def validation_loss(
    model: MovieRecommenderNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for user_ids, movie_ids, ages, genres, labels in loader:
            predictions = model(
                user_ids.to(device),
                movie_ids.to(device),
                ages.to(device),
                genres.to(device),
            )
            labels = labels.to(device)
            loss = criterion(predictions, labels)

            batch_size = len(labels)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

    return total_loss / total_examples


def train_with_early_stopping(
    model: MovieRecommenderNN,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    criterion: nn.Module,
    model_path: Path,
    device: torch.device,
    seed: int,
) -> MovieRecommenderNN:
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Training and validation datasets must both be non-empty.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_training_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        current_val_loss = validation_loss(
            model,
            val_loader,
            criterion,
            device,
        )

        print(
            f"{model.mode.capitalize()} epoch {epoch:02d}/{EPOCHS}: "
            f"train_loss={train_loss:.4f}, val_loss={current_val_loss:.4f}"
        )

        if current_val_loss < best_val_loss - 1e-6:
            best_val_loss = current_val_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping {model.mode} training.")
                break

    if best_state is None:
        raise RuntimeError(f"No best checkpoint was produced for {model.mode} model.")

    model.load_state_dict(best_state)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, model_path)
    print(f"Saved best {model.mode} weights to {model_path}")

    return model


def predict_pairs(
    model: MovieRecommenderNN,
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    age_features_by_user: np.ndarray,
    genre_features_by_movie: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, len(user_ids), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(user_ids))
            batch_users = np.asarray(user_ids[start:end], dtype=np.int64)
            batch_movies = np.asarray(movie_ids[start:end], dtype=np.int64)

            user_tensor = torch.from_numpy(batch_users).to(device)
            movie_tensor = torch.from_numpy(batch_movies).to(device)
            age_tensor = torch.from_numpy(
                age_features_by_user[batch_users]
            ).to(device)
            genre_tensor = torch.from_numpy(
                genre_features_by_movie[batch_movies]
            ).to(device)

            output = model(user_tensor, movie_tensor, age_tensor, genre_tensor)
            if model.mode == "implicit":
                output = torch.sigmoid(output)
            predictions.append(output.detach().cpu().numpy())

    if not predictions:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(predictions)


def evaluate_ranking(
    model: MovieRecommenderNN,
    test: pd.DataFrame,
    train: pd.DataFrame,
    catalog_movie_ids: np.ndarray,
    age_features_by_user: np.ndarray,
    genre_features_by_movie: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    seen_by_user = build_forbidden_movies(train)
    relevant_by_user = test.groupby("user_idx")["movie_idx"].apply(set)

    hits = []
    ndcgs = []

    for user_idx, relevant_movies in relevant_by_user.items():
        user_idx = int(user_idx)
        seen_movies = seen_by_user.get(user_idx, set())
        candidate_movies = np.asarray(
            [
                movie_idx
                for movie_idx in catalog_movie_ids
                if int(movie_idx) not in seen_movies
            ],
            dtype=np.int64,
        )

        if len(candidate_movies) == 0:
            hits.append(0.0)
            ndcgs.append(0.0)
            continue

        candidate_users = np.full(
            len(candidate_movies),
            user_idx,
            dtype=np.int64,
        )
        scores = predict_pairs(
            model=model,
            user_ids=candidate_users,
            movie_ids=candidate_movies,
            age_features_by_user=age_features_by_user,
            genre_features_by_movie=genre_features_by_movie,
            device=device,
        )

        order = np.lexsort((candidate_movies, -scores))
        recommendations = candidate_movies[order[:TOP_K]]

        hits.append(
            float(any(int(movie_idx) in relevant_movies for movie_idx in recommendations))
        )

        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, movie_idx in enumerate(recommendations)
            if int(movie_idx) in relevant_movies
        )
        ideal_relevant_count = min(TOP_K, len(relevant_movies))
        idcg = sum(
            1.0 / np.log2(rank + 2)
            for rank in range(ideal_relevant_count)
        )
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(hits)), float(np.mean(ndcgs))


def append_metrics(rows: list[dict[str, float | str]]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "metrics.csv"
    new_metrics = pd.DataFrame(rows)

    if metrics_path.exists():
        existing_metrics = pd.read_csv(metrics_path)
        required_columns = {"baseline", "rmse", "hr_at_10", "ndcg_at_10"}
        missing = required_columns.difference(existing_metrics.columns)
        if missing:
            raise ValueError(
                f"{metrics_path} is missing expected columns: "
                + ", ".join(sorted(missing))
            )
        new_metrics = pd.concat(
            [existing_metrics, new_metrics],
            ignore_index=True,
        )

    new_metrics.to_csv(metrics_path, index=False)
    return metrics_path


def main() -> None:
    set_random_seeds(RANDOM_SEED)

    train = prepare_interactions(
        load_csv(
            DATA_DIR / "train.csv",
            {"user_idx", "movie_idx", "rating"},
        ),
        "train.csv",
    )
    validation = prepare_interactions(
        load_csv(
            DATA_DIR / "val.csv",
            {"user_idx", "movie_idx", "rating"},
        ),
        "val.csv",
    )
    test = prepare_interactions(
        load_csv(
            DATA_DIR / "test.csv",
            {"user_idx", "movie_idx", "rating"},
        ),
        "test.csv",
    )
    movies_meta = load_csv(
        DATA_DIR / "movies_meta.csv",
        {"movie_idx"},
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

    if movies_meta["movie_idx"].isna().any():
        raise ValueError("movies_meta.csv contains missing movie_idx values.")
    movies_meta = movies_meta.copy()
    movies_meta["movie_idx"] = movies_meta["movie_idx"].astype(int)
    if movies_meta["movie_idx"].duplicated().any():
        raise ValueError("movies_meta.csv contains duplicate movie_idx values.")

    if train.empty or validation.empty or test.empty:
        raise ValueError("train.csv, val.csv, and test.csv must all be non-empty.")

    num_users = max(
        int(train["user_idx"].max()),
        int(validation["user_idx"].max()),
        int(test["user_idx"].max()),
    ) + 1
    num_movies = max(
        int(movies_meta["movie_idx"].max()),
        int(train["movie_idx"].max()),
        int(validation["movie_idx"].max()),
        int(test["movie_idx"].max()),
    ) + 1

    age_features_by_user, genre_features_by_movie = build_feature_matrices(
        train=train,
        movies_meta=movies_meta,
        num_users=num_users,
        num_movies=num_movies,
        age_columns=age_columns,
        genre_columns=genre_columns,
    )

    catalog_movie_ids = np.sort(
        movies_meta["movie_idx"].unique().astype(np.int64)
    )
    catalog_movie_id_set = set(catalog_movie_ids.tolist())
    unknown_test_movies = set(test["movie_idx"]) - catalog_movie_id_set
    if unknown_test_movies:
        raise ValueError(
            "test.csv contains movie_idx values missing from movies_meta.csv: "
            + ", ".join(map(str, sorted(unknown_test_movies)[:10]))
        )

    unknown_val_movies = set(validation["movie_idx"]) - catalog_movie_id_set
    if unknown_val_movies:
        raise ValueError(
            "val.csv contains movie_idx values missing from movies_meta.csv: "
            + ", ".join(map(str, sorted(unknown_val_movies)[:10]))
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}.")

    explicit_train_dataset = make_tensor_dataset(
        user_ids=train["user_idx"].to_numpy(),
        movie_ids=train["movie_idx"].to_numpy(),
        labels=train["rating"].to_numpy(),
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
    )
    explicit_val_dataset = make_tensor_dataset(
        user_ids=validation["user_idx"].to_numpy(),
        movie_ids=validation["movie_idx"].to_numpy(),
        labels=validation["rating"].to_numpy(),
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
    )

    explicit_model = MovieRecommenderNN(
        num_users=num_users,
        num_movies=num_movies,
        num_age_features=len(age_columns),
        num_genre_features=len(genre_columns),
        embedding_dim=EMBEDDING_DIM,
        mode="explicit",
    ).to(device)

    explicit_model = train_with_early_stopping(
        model=explicit_model,
        train_dataset=explicit_train_dataset,
        val_dataset=explicit_val_dataset,
        criterion=nn.MSELoss(),
        model_path=MODELS_DIR / "explicit_model.pt",
        device=device,
        seed=RANDOM_SEED,
    )

    test_users = test["user_idx"].to_numpy(dtype=np.int64)
    test_movies = test["movie_idx"].to_numpy(dtype=np.int64)
    test_ratings = test["rating"].to_numpy(dtype=np.float32)

    explicit_predictions = predict_pairs(
        model=explicit_model,
        user_ids=test_users,
        movie_ids=test_movies,
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
        device=device,
    )
    explicit_rmse = float(np.sqrt(np.mean((explicit_predictions - test_ratings) ** 2)))
    explicit_hr, explicit_ndcg = evaluate_ranking(
        model=explicit_model,
        test=test,
        train=train,
        catalog_movie_ids=catalog_movie_ids,
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
        device=device,
    )

    train_forbidden = build_forbidden_movies(train)
    train_rng = np.random.default_rng(RANDOM_SEED)
    implicit_train_arrays = make_implicit_examples(
        positives=train,
        forbidden_by_user=train_forbidden,
        candidate_movie_ids=catalog_movie_ids,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        rng=train_rng,
    )
    implicit_train_dataset = make_tensor_dataset(
        user_ids=implicit_train_arrays[0],
        movie_ids=implicit_train_arrays[1],
        labels=implicit_train_arrays[2],
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
    )

    train_and_val = pd.concat([train, validation], ignore_index=True)
    val_forbidden = build_forbidden_movies(train_and_val)
    val_rng = np.random.default_rng(RANDOM_SEED + 1)
    implicit_val_arrays = make_implicit_examples(
        positives=validation,
        forbidden_by_user=val_forbidden,
        candidate_movie_ids=catalog_movie_ids,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        rng=val_rng,
    )
    implicit_val_dataset = make_tensor_dataset(
        user_ids=implicit_val_arrays[0],
        movie_ids=implicit_val_arrays[1],
        labels=implicit_val_arrays[2],
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
    )

    implicit_model = MovieRecommenderNN(
        num_users=num_users,
        num_movies=num_movies,
        num_age_features=len(age_columns),
        num_genre_features=len(genre_columns),
        embedding_dim=EMBEDDING_DIM,
        mode="implicit",
    ).to(device)

    implicit_model = train_with_early_stopping(
        model=implicit_model,
        train_dataset=implicit_train_dataset,
        val_dataset=implicit_val_dataset,
        criterion=nn.BCEWithLogitsLoss(),
        model_path=MODELS_DIR / "implicit_model.pt",
        device=device,
        seed=RANDOM_SEED + 2,
    )

    all_known_interactions = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )
    test_forbidden = build_forbidden_movies(all_known_interactions)
    test_rng = np.random.default_rng(RANDOM_SEED + 3)
    implicit_test_arrays = make_implicit_examples(
        positives=test,
        forbidden_by_user=test_forbidden,
        candidate_movie_ids=catalog_movie_ids,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        rng=test_rng,
    )
    implicit_test_probabilities = predict_pairs(
        model=implicit_model,
        user_ids=implicit_test_arrays[0],
        movie_ids=implicit_test_arrays[1],
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
        device=device,
    )
    implicit_rmse = float(
        np.sqrt(
            np.mean(
                (implicit_test_probabilities - implicit_test_arrays[2]) ** 2
            )
        )
    )
    implicit_hr, implicit_ndcg = evaluate_ranking(
        model=implicit_model,
        test=test,
        train=train,
        catalog_movie_ids=catalog_movie_ids,
        age_features_by_user=age_features_by_user,
        genre_features_by_movie=genre_features_by_movie,
        device=device,
    )

    metric_rows: list[dict[str, float | str]] = [
        {
            "baseline": "PyTorch Explicit Model",
            "rmse": explicit_rmse,
            "hr_at_10": explicit_hr,
            "ndcg_at_10": explicit_ndcg,
        },
        {
            "baseline": "PyTorch Implicit Model",
            "rmse": implicit_rmse,
            "hr_at_10": implicit_hr,
            "ndcg_at_10": implicit_ndcg,
        },
    ]

    metrics_path = append_metrics(metric_rows)

    print("\nTest metrics:")
    for row in metric_rows:
        print(
            f"{row['baseline']}: "
            f"RMSE={row['rmse']:.4f}, "
            f"HR@{TOP_K}={row['hr_at_10']:.4f}, "
            f"NDCG@{TOP_K}={row['ndcg_at_10']:.4f}"
        )
    print(
        "Implicit RMSE uses binary labels for test interactions and "
        f"{NEGATIVES_PER_POSITIVE} sampled negatives per interaction."
    )
    print(f"Appended metrics to {metrics_path}")


if __name__ == "__main__":
    main()