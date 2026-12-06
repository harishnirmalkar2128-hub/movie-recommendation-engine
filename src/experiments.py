from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MovieRecommenderNN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
IMPLICIT_MODEL_PATH = MODELS_DIR / "implicit_model.pt"

EMBEDDING_DIMS = [8, 16, 32, 64]
REGULARIZATION_SETTINGS = [
    {
        "label": "dropout=0.2, weight_decay=1e-5",
        "dropout": 0.2,
        "weight_decay": 1e-5,
    },
    {
        "label": "dropout=0.0, weight_decay=0.0",
        "dropout": 0.0,
        "weight_decay": 0.0,
    },
]

BATCH_SIZE = 1024
EPOCHS = 50
PATIENCE = 5
LEARNING_RATE = 1e-3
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: "
            + ", ".join(sorted(missing))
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
    age_by_user = np.zeros((num_users, len(age_columns)), dtype=np.float32)
    user_rows = train[["user_idx", *age_columns]].drop_duplicates()

    if user_rows["user_idx"].duplicated().any():
        raise ValueError("A user has inconsistent age bucket features in train.csv.")

    user_ids = user_rows["user_idx"].to_numpy(dtype=np.int64)
    if (user_ids < 0).any() or (user_ids >= num_users).any():
        raise ValueError("train.csv contains user_idx values outside the valid range.")
    age_by_user[user_ids] = user_rows[age_columns].fillna(0).to_numpy(
        dtype=np.float32
    )

    genre_by_movie = np.zeros((num_movies, len(genre_columns)), dtype=np.float32)
    movie_rows = movies_meta[["movie_idx", *genre_columns]].drop_duplicates(
        subset=["movie_idx"]
    )
    movie_ids = movie_rows["movie_idx"].to_numpy(dtype=np.int64)
    if (movie_ids < 0).any() or (movie_ids >= num_movies).any():
        raise ValueError(
            "movies_meta.csv contains movie_idx values outside the valid range."
        )
    genre_by_movie[movie_ids] = movie_rows[genre_columns].fillna(0).to_numpy(
        dtype=np.float32
    )

    return age_by_user, genre_by_movie


def build_forbidden_movies(
    interactions: pd.DataFrame,
) -> dict[int, set[int]]:
    return {
        int(user_idx): set(group["movie_idx"].astype(int).tolist())
        for user_idx, group in interactions.groupby("user_idx")
    }


def make_implicit_examples(
    positives: pd.DataFrame,
    forbidden_by_user: dict[int, set[int]],
    catalog_movie_ids: np.ndarray,
    negatives_per_positive: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                    for movie_idx in catalog_movie_ids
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


def make_tensor_dataset(
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    labels: np.ndarray,
    age_by_user: np.ndarray,
    genre_by_movie: np.ndarray,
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
        torch.from_numpy(age_by_user[user_ids]),
        torch.from_numpy(genre_by_movie[movie_ids]),
        torch.from_numpy(labels),
    )


def set_model_dropout(model: MovieRecommenderNN, dropout: float) -> None:
    """Set dropout on the existing model without changing its architecture."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = dropout


def train_epoch(
    model: MovieRecommenderNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for user_ids, movie_ids, ages, genres, labels in loader:
        user_ids = user_ids.to(DEVICE)
        movie_ids = movie_ids.to(DEVICE)
        ages = ages.to(DEVICE)
        genres = genres.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logits = model(user_ids, movie_ids, ages, genres)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = len(labels)
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def calculate_loss(
    model: MovieRecommenderNN,
    loader: DataLoader,
    criterion: nn.Module,
) -> float:
    model.eval()
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for user_ids, movie_ids, ages, genres, labels in loader:
            logits = model(
                user_ids.to(DEVICE),
                movie_ids.to(DEVICE),
                ages.to(DEVICE),
                genres.to(DEVICE),
            )
            labels = labels.to(DEVICE)
            loss = criterion(logits, labels)

            batch_size = len(labels)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

    return total_loss / total_examples


def fit_with_early_stopping(
    model: MovieRecommenderNN,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    weight_decay: float,
    seed: int,
) -> MovieRecommenderNN:
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Training and validation datasets must both be non-empty.")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        training_loss = train_epoch(model, train_loader, criterion, optimizer)
        current_val_loss = calculate_loss(model, val_loader, criterion)

        print(
            f"  epoch {epoch:02d}/{EPOCHS}: "
            f"train_loss={training_loss:.4f}, val_loss={current_val_loss:.4f}"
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
                print("  early stopping")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best model checkpoint.")

    model.load_state_dict(best_state)
    return model


def predict_probabilities(
    model: MovieRecommenderNN,
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    age_by_user: np.ndarray,
    genre_by_movie: np.ndarray,
) -> np.ndarray:
    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, len(user_ids), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(user_ids))
            batch_users = np.asarray(user_ids[start:end], dtype=np.int64)
            batch_movies = np.asarray(movie_ids[start:end], dtype=np.int64)

            logits = model(
                torch.from_numpy(batch_users).to(DEVICE),
                torch.from_numpy(batch_movies).to(DEVICE),
                torch.from_numpy(age_by_user[batch_users]).to(DEVICE),
                torch.from_numpy(genre_by_movie[batch_movies]).to(DEVICE),
            )
            predictions.append(torch.sigmoid(logits).cpu().numpy())

    if not predictions:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(predictions)


def evaluate_ranking(
    model: MovieRecommenderNN,
    test: pd.DataFrame,
    train: pd.DataFrame,
    catalog_movie_ids: np.ndarray,
    age_by_user: np.ndarray,
    genre_by_movie: np.ndarray,
) -> tuple[float, float]:
    seen_by_user = build_forbidden_movies(train)
    relevant_by_user = test.groupby("user_idx")["movie_idx"].apply(set)

    hits = []
    ndcgs = []

    for user_idx, relevant_movies in relevant_by_user.items():
        user_idx = int(user_idx)
        seen = seen_by_user.get(user_idx, set())
        candidates = np.asarray(
            [
                movie_idx
                for movie_idx in catalog_movie_ids
                if int(movie_idx) not in seen
            ],
            dtype=np.int64,
        )

        if len(candidates) == 0:
            hits.append(0.0)
            ndcgs.append(0.0)
            continue

        candidate_users = np.full(len(candidates), user_idx, dtype=np.int64)
        scores = predict_probabilities(
            model=model,
            user_ids=candidate_users,
            movie_ids=candidates,
            age_by_user=age_by_user,
            genre_by_movie=genre_by_movie,
        )

        order = np.lexsort((candidates, -scores))
        recommendations = candidates[order[:TOP_K]]

        hits.append(
            float(
                any(int(movie_idx) in relevant_movies for movie_idx in recommendations)
            )
        )

        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, movie_idx in enumerate(recommendations)
            if int(movie_idx) in relevant_movies
        )
        ideal_count = min(TOP_K, len(relevant_movies))
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_count))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(hits)), float(np.mean(ndcgs))


def evaluate_binary_rmse(
    model: MovieRecommenderNN,
    test_examples: tuple[np.ndarray, np.ndarray, np.ndarray],
    age_by_user: np.ndarray,
    genre_by_movie: np.ndarray,
) -> float:
    user_ids, movie_ids, labels = test_examples
    probabilities = predict_probabilities(
        model=model,
        user_ids=user_ids,
        movie_ids=movie_ids,
        age_by_user=age_by_user,
        genre_by_movie=genre_by_movie,
    )
    return float(np.sqrt(np.mean((probabilities - labels) ** 2)))


def make_tsne_plot() -> Path:
    if not IMPLICIT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained implicit model was not found: {IMPLICIT_MODEL_PATH}"
        )

    movies_meta = load_csv(
        DATA_DIR / "movies_meta.csv",
        {"movie_idx", "movie_id", "title"},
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

    state_dict = torch.load(
        IMPLICIT_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    user_embedding_weights = state_dict.get("user_embedding.weight")
    movie_embedding_weights = state_dict.get("movie_embedding.weight")
    if user_embedding_weights is None or movie_embedding_weights is None:
        raise ValueError(
            "The saved implicit model does not contain expected embedding weights."
        )

    user_age_columns = [
        column for column in AGE_FEATURE_COLUMNS
        if column in load_csv(
            DATA_DIR / "train.csv",
            {"user_idx", *AGE_FEATURE_COLUMNS},
        ).columns
    ]
    if not user_age_columns:
        raise ValueError("train.csv has no expected age bucket feature columns.")

    model = MovieRecommenderNN(
        num_users=user_embedding_weights.shape[0],
        num_movies=movie_embedding_weights.shape[0],
        num_age_features=len(user_age_columns),
        num_genre_features=len(genre_columns),
        embedding_dim=movie_embedding_weights.shape[1],
        mode="implicit",
    ).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    movie_indices = movies_meta["movie_idx"].to_numpy(dtype=np.int64)
    if (
        (movie_indices < 0).any()
        or (movie_indices >= movie_embedding_weights.shape[0]).any()
    ):
        raise ValueError(
            "movies_meta.csv contains movie indices outside the saved model."
        )

    embeddings = (
        movie_embedding_weights[movie_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    if len(embeddings) < 2:
        raise ValueError("At least two movies are required to create a t-SNE plot.")

    perplexity = min(30.0, max(1.0, (len(embeddings) - 1) / 3.0))
    coordinates = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_SEED,
    ).fit_transform(embeddings)

    def primary_genre(row: pd.Series) -> str:
        genres = [
            column[len("genre_"):]
            for column in genre_columns
            if column != "genre_unknown" and int(row[column]) == 1
        ]
        return genres[0] if genres else "Unknown"

    plot_data = movies_meta.reset_index(drop=True).copy()
    plot_data["primary_genre"] = plot_data.apply(primary_genre, axis=1)
    plot_data["tsne_x"] = coordinates[:, 0]
    plot_data["tsne_y"] = coordinates[:, 1]
    plot_data["title"] = plot_data["title"].fillna("Unknown title")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = RESULTS_DIR / "tsne_movies.png"

    genres = sorted(plot_data["primary_genre"].unique())
    color_map = plt.get_cmap("tab20", max(len(genres), 1))

    fig, ax = plt.subplots(figsize=(13, 9))
    for genre_index, genre in enumerate(genres):
        subset = plot_data.loc[plot_data["primary_genre"] == genre]
        ax.scatter(
            subset["tsne_x"],
            subset["tsne_y"],
            s=24,
            alpha=0.75,
            color=color_map(genre_index),
            label=genre,
            edgecolors="none",
        )

    ax.set_title("Movie Embeddings by Primary Genre", fontsize=16, pad=14)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
    ax.legend(
        title="Primary genre",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return plot_path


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

    if train.empty or validation.empty or test.empty:
        raise ValueError("train.csv, val.csv, and test.csv must all be non-empty.")

    age_columns = [
        column for column in AGE_FEATURE_COLUMNS
        if column in train.columns
    ]
    if not age_columns:
        raise ValueError("train.csv has no expected age bucket feature columns.")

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

    age_by_user, genre_by_movie = build_feature_matrices(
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
    catalog_set = set(catalog_movie_ids.tolist())
    unknown_test_movies = set(test["movie_idx"]) - catalog_set
    if unknown_test_movies:
        raise ValueError(
            "test.csv contains movie_idx values missing from movies_meta.csv: "
            + ", ".join(map(str, sorted(unknown_test_movies)[:10]))
        )

    # Reuse the same sampled examples for every ablation configuration.
    train_rng = np.random.default_rng(RANDOM_SEED)
    train_examples = make_implicit_examples(
        positives=train,
        forbidden_by_user=build_forbidden_movies(train),
        catalog_movie_ids=catalog_movie_ids,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        rng=train_rng,
    )

    train_and_val = pd.concat([train, validation], ignore_index=True)
    val_rng = np.random.default_rng(RANDOM_SEED + 1)
    val_examples = make_implicit_examples(
        positives=validation,
        forbidden_by_user=build_forbidden_movies(train_and_val),
        catalog_movie_ids=catalog_movie_ids,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        rng=val_rng,
    )

    train_dataset = make_tensor_dataset(
        *train_examples,
        age_by_user=age_by_user,
        genre_by_movie=genre_by_movie,
    )
    val_dataset = make_tensor_dataset(
        *val_examples,
        age_by_user=age_by_user,
        genre_by_movie=genre_by_movie,
    )

    test_forbidden = build_forbidden_movies(
        pd.concat([train, validation, test], ignore_index=True)
    )
    test_rng = np.random.default_rng(RANDOM_SEED + 2)
    test_examples = make_implicit_examples(
        positives=test,
        forbidden_by_user=test_forbidden,
        catalog_movie_ids=catalog_movie_ids,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        rng=test_rng,
    )

    rows = []
    total_runs = len(EMBEDDING_DIMS) * len(REGULARIZATION_SETTINGS)
    run_number = 0

    for embedding_dim in EMBEDDING_DIMS:
        for regularization in REGULARIZATION_SETTINGS:
            run_number += 1
            run_seed = RANDOM_SEED + run_number
            set_random_seeds(run_seed)

            print(
                f"\n[{run_number}/{total_runs}] "
                f"embedding_dim={embedding_dim}, "
                f"{regularization['label']}"
            )

            model = MovieRecommenderNN(
                num_users=num_users,
                num_movies=num_movies,
                num_age_features=len(age_columns),
                num_genre_features=len(genre_columns),
                embedding_dim=embedding_dim,
                mode="implicit",
            ).to(DEVICE)
            set_model_dropout(model, regularization["dropout"])

            model = fit_with_early_stopping(
                model=model,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                weight_decay=regularization["weight_decay"],
                seed=run_seed,
            )

            rmse_value = evaluate_binary_rmse(
                model=model,
                test_examples=test_examples,
                age_by_user=age_by_user,
                genre_by_movie=genre_by_movie,
            )
            hr_at_10, ndcg_at_10 = evaluate_ranking(
                model=model,
                test=test,
                train=train,
                catalog_movie_ids=catalog_movie_ids,
                age_by_user=age_by_user,
                genre_by_movie=genre_by_movie,
            )

            rows.append(
                {
                    "Embedding Size": embedding_dim,
                    "Regularization": regularization["label"],
                    "RMSE": rmse_value,
                    "HR@10": hr_at_10,
                    "NDCG@10": ndcg_at_10,
                }
            )
            print(
                f"  RMSE={rmse_value:.4f}, "
                f"HR@10={hr_at_10:.4f}, "
                f"NDCG@10={ndcg_at_10:.4f}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table_path = RESULTS_DIR / "ablation_table.csv"
    comparison = pd.DataFrame(
        rows,
        columns=[
            "Embedding Size",
            "Regularization",
            "RMSE",
            "HR@10",
            "NDCG@10",
        ],
    )
    comparison.to_csv(table_path, index=False)
    print(f"\nAblation comparison saved to {table_path}")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    tsne_path = make_tsne_plot()
    print(f"Movie embedding plot saved to {tsne_path}")


if __name__ == "__main__":
    main()