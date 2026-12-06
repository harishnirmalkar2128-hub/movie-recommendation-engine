import torch
from torch import nn


class MovieRecommenderNN(nn.Module):
    """MLP recommender for explicit ratings or implicit interaction logits."""

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        num_age_features: int,
        num_genre_features: int,
        embedding_dim: int = 32,
        mode: str = "explicit",
    ) -> None:
        super().__init__()

        if mode not in {"explicit", "implicit"}:
            raise ValueError("mode must be either 'explicit' or 'implicit'.")
        if num_users <= 0 or num_movies <= 0:
            raise ValueError("num_users and num_movies must both be positive.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if num_age_features < 0 or num_genre_features < 0:
            raise ValueError("Feature dimensions cannot be negative.")

        self.mode = mode
        self.num_age_features = num_age_features
        self.num_genre_features = num_genre_features

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)

        input_dim = (
            embedding_dim * 2
            + num_age_features
            + num_genre_features
        )

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        user_ids: torch.Tensor,
        movie_ids: torch.Tensor,
        age_features: torch.Tensor,
        genre_features: torch.Tensor,
    ) -> torch.Tensor:
        user_vector = self.user_embedding(user_ids.long())
        movie_vector = self.movie_embedding(movie_ids.long())

        age_features = age_features.float()
        genre_features = genre_features.float()

        if age_features.ndim != 2 or age_features.shape[1] != self.num_age_features:
            raise ValueError(
                f"age_features must have shape (batch_size, {self.num_age_features})."
            )
        if genre_features.ndim != 2 or genre_features.shape[1] != self.num_genre_features:
            raise ValueError(
                "genre_features must have shape "
                f"(batch_size, {self.num_genre_features})."
            )

        combined = torch.cat(
            [user_vector, movie_vector, age_features, genre_features],
            dim=1,
        )
        return self.mlp(combined).squeeze(1)