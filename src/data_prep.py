from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path
from urllib.request import urlopen
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import pandas as pd


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EXTRACTED_DATA_DIR = DATA_DIR / "ml-100k"

GENRE_NAMES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

AGE_BUCKETS = [
    "under 18",
    "18-24",
    "25-34",
    "35-44",
    "45-49",
    "50-55",
    "56+",
]

AGE_FEATURE_COLUMNS = [
    "age_under_18",
    "age_18_24",
    "age_25_34",
    "age_35_44",
    "age_45_49",
    "age_50_55",
    "age_56_plus",
]


def ensure_dataset() -> Path:
    """Download and extract MovieLens 100K when its source files are missing."""
    required_files = ["u.data", "u.item", "u.user"]

    if all((EXTRACTED_DATA_DIR / name).is_file() for name in required_files):
        return EXTRACTED_DATA_DIR

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DATA_DIR / "ml-100k.zip"

    print(f"Downloading MovieLens 100K from {MOVIELENS_URL}...")
    with urlopen(MOVIELENS_URL, timeout=60) as response:
        archive_path.write_bytes(response.read())

    print(f"Extracting dataset into {DATA_DIR}...")
    with zipfile.ZipFile(archive_path, "r") as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise RuntimeError(f"The downloaded dataset archive is corrupted: {bad_file}")
        archive.extractall(DATA_DIR)

    missing_files = [
        name for name in required_files
        if not (EXTRACTED_DATA_DIR / name).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "The extracted MovieLens dataset is missing required files: "
            + ", ".join(missing_files)
        )

    return EXTRACTED_DATA_DIR


def load_source_data(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read MovieLens ratings, movie metadata, and user metadata."""
    ratings = pd.read_csv(
        dataset_dir / "u.data",
        sep="\t",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    ratings["user_id"] = ratings["user_id"].astype(int)
    ratings["movie_id"] = ratings["movie_id"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings["timestamp"] = ratings["timestamp"].astype(int)
    ratings["_interaction_order"] = range(len(ratings))

    movie_columns = [
        "movie_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        *[f"genre_{name}" for name in GENRE_NAMES],
    ]
    movies = pd.read_csv(
        dataset_dir / "u.item",
        sep="|",
        header=None,
        names=movie_columns,
        encoding="latin-1",
    )
    movies["movie_id"] = movies["movie_id"].astype(int)
    genre_columns = [f"genre_{name}" for name in GENRE_NAMES]
    movies[genre_columns] = movies[genre_columns].fillna(0).astype(int)

    users = pd.read_csv(
        dataset_dir / "u.user",
        sep="|",
        header=None,
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        dtype={"zip_code": str},
    )
    users["user_id"] = users["user_id"].astype(int)
    users["age"] = users["age"].astype(int)

    return ratings, movies, users


def make_age_metadata(users: pd.DataFrame) -> pd.DataFrame:
    """Add age bucket labels and one-hot age bucket columns to user metadata."""
    result = users.copy()

    result["age_bucket"] = pd.cut(
        result["age"],
        bins=[float("-inf"), 17, 24, 34, 44, 49, 55, float("inf")],
        labels=AGE_BUCKETS,
        right=True,
        include_lowest=True,
    )

    bucket_to_column = dict(zip(AGE_BUCKETS, AGE_FEATURE_COLUMNS))
    for bucket, column in bucket_to_column.items():
        result[column] = (result["age_bucket"] == bucket).astype(int)

    result["age_bucket"] = result["age_bucket"].astype(str)
    return result


def save_mapping(mapping: dict[int, int], name: str) -> None:
    """Save an ID-to-index mapping as both JSON and pickle."""
    json_path = DATA_DIR / f"{name}.json"
    pickle_path = DATA_DIR / f"{name}.pkl"

    json_mapping = {str(raw_id): index for raw_id, index in mapping.items()}
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(json_mapping, file, indent=2, sort_keys=True)

    with pickle_path.open("wb") as file:
        pickle.dump(mapping, file, protocol=pickle.HIGHEST_PROTOCOL)


def split_leave_one_out(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign each user's latest interaction to test, second latest to validation."""
    ordered = ratings.sort_values(
        ["user_idx", "timestamp", "_interaction_order"],
        kind="mergesort",
    ).copy()

    interaction_counts = ordered.groupby("user_idx")["movie_id"].transform("size")
    if (interaction_counts < 3).any():
        raise ValueError(
            "Leave-one-out splitting requires at least three interactions per user."
        )

    position_from_latest = ordered.groupby("user_idx").cumcount(ascending=False)

    train = ordered.loc[position_from_latest >= 2].copy()
    validation = ordered.loc[position_from_latest == 1].copy()
    test = ordered.loc[position_from_latest == 0].copy()

    output_columns = [
        column for column in ordered.columns
        if column != "_interaction_order"
    ]

    return (
        train[output_columns].reset_index(drop=True),
        validation[output_columns].reset_index(drop=True),
        test[output_columns].reset_index(drop=True),
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dir = ensure_dataset()
    ratings, movies, users = load_source_data(dataset_dir)

    user_ids = sorted(set(ratings["user_id"]) | set(users["user_id"]))
    movie_ids = sorted(set(ratings["movie_id"]) | set(movies["movie_id"]))

    user_id_to_index = {user_id: index for index, user_id in enumerate(user_ids)}
    movie_id_to_index = {movie_id: index for index, movie_id in enumerate(movie_ids)}

    save_mapping(user_id_to_index, "user_id_to_index")
    save_mapping(movie_id_to_index, "movie_id_to_index")

    ratings["user_idx"] = ratings["user_id"].map(user_id_to_index).astype(int)
    ratings["movie_idx"] = ratings["movie_id"].map(movie_id_to_index).astype(int)

    users = make_age_metadata(users)
    users["user_idx"] = users["user_id"].map(user_id_to_index).astype(int)

    user_features = users[["user_idx", "age_bucket", *AGE_FEATURE_COLUMNS]]
    ratings = ratings.merge(
        user_features,
        on="user_idx",
        how="left",
        validate="many_to_one",
    )

    if ratings["age_bucket"].isna().any():
        raise ValueError("Some ratings could not be matched to user age metadata.")

    genre_columns = [f"genre_{name}" for name in GENRE_NAMES]
    movies["movie_idx"] = movies["movie_id"].map(movie_id_to_index).astype(int)
    movies_meta = movies[
        ["movie_id", "movie_idx", "title", "release_date", *genre_columns]
    ].sort_values("movie_idx").reset_index(drop=True)

    train, validation, test = split_leave_one_out(ratings)

    train.to_csv(DATA_DIR / "train.csv", index=False, encoding="utf-8")
    validation.to_csv(DATA_DIR / "val.csv", index=False, encoding="utf-8")
    test.to_csv(DATA_DIR / "test.csv", index=False, encoding="utf-8")
    movies_meta.to_csv(DATA_DIR / "movies_meta.csv", index=False, encoding="utf-8")

    user_meta = users[
        [
            "user_id",
            "user_idx",
            "age",
            "gender",
            "occupation",
            "zip_code",
            "age_bucket",
            *AGE_FEATURE_COLUMNS,
        ]
    ].sort_values("user_idx").reset_index(drop=True)
    user_meta.to_csv(DATA_DIR / "users_meta.csv", index=False, encoding="utf-8")

    print(f"Prepared {len(train):,} training interactions.")
    print(f"Prepared {len(validation):,} validation interactions.")
    print(f"Prepared {len(test):,} test interactions.")
    print(f"Saved processed data and mappings to {DATA_DIR}.")


if __name__ == "__main__":
    main()