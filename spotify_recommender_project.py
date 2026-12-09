"""Spotify Song Recommender and Genre Classifier (KNN)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = Path("data/spotify_songs.csv")
DROP_COLUMNS = ["title", "type", "Unnamed: 0", "uri", "track_href", "analysis_url"]
FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
    "time_signature",
]
CLASSIFIER_FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def load_and_clean_songs(
    csv_path: Path,
    id_col: str = "id",
    name_col: str = "song_name",
) -> tuple[pd.DataFrame, List[str]]:
    """Load dataset from disk, drop unwanted columns, and deduplicate records."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Place your CSV in 'data/' or pass --data."
        )

    df = pd.read_csv(csv_path)
    df = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns])
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    if id_col in df.columns:
        df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)

    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    if not available_features:
        raise ValueError("No expected audio feature columns found in the dataset.")

    if name_col not in df.columns:
        for fallback in ("track_name", "name"):
            if fallback in df.columns:
                df = df.rename(columns={fallback: name_col})
                break

    return df, available_features


def evaluate_genre_classifier(
    df: pd.DataFrame,
    target_col: str = "genre",
    n_neighbors: int = 3,
) -> Optional[float]:
    """Optional supervised baseline to predict genre from audio features."""
    if target_col not in df.columns:
        return None

    feat_cols = [col for col in CLASSIFIER_FEATURES if col in df.columns]
    X = df[feat_cols]
    y = df[target_col]

    # Stratify only when every class has at least 2 samples
    stratify_target = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify_target
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    clf.fit(X_train_scaled, y_train)
    predictions = clf.predict(X_test_scaled)
    return float(accuracy_score(y_test, predictions))


class SpotifyRecommender:
    """Unsupervised cosine NearestNeighbors recommender over scaled audio features."""

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        id_col: str = "id",
        name_col: str = "song_name",
        n_neighbors: int = 10,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.id_col = id_col if id_col in self.df.columns else None
        self.name_col = name_col if name_col in self.df.columns else None

        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(self.df[self.feature_cols])

        self.model = NearestNeighbors(
            n_neighbors=min(n_neighbors + 1, len(self.df)),
            metric="cosine",
        )
        self.model.fit(self.X_scaled)

        if self.id_col:
            self.id_to_index = {
                track_id: idx for idx, track_id in enumerate(self.df[self.id_col])
            }
        else:
            self.id_to_index = {}

    def _output_cols(self) -> List[str]:
        cols = [c for c in [self.id_col, self.name_col, "genre"] if c and c in self.df.columns]
        return cols

    def recommend_by_seed_id(self, seed_id: object, k: int = 10) -> pd.DataFrame:
        if not self.id_col or seed_id not in self.id_to_index:
            raise ValueError(f"Track ID '{seed_id}' not found.")

        idx = self.id_to_index[seed_id]
        _, indices = self.model.kneighbors(
            self.X_scaled[idx : idx + 1],
            n_neighbors=min(k + 1, len(self.df)),
        )
        rec_indices = [i for i in indices[0] if i != idx][:k]
        return self.df.iloc[rec_indices][self._output_cols()]

    def recommend_by_name(self, seed_name: str, k: int = 10) -> pd.DataFrame:
        if not self.name_col:
            raise ValueError("No song name column available in dataset.")

        query = seed_name.strip().lower()
        matches = self.df[self.df[self.name_col].astype(str).str.lower() == query]
        if matches.empty:
            matches = self.df[
                self.df[self.name_col].astype(str).str.lower().str.contains(query, na=False)
            ]
        if matches.empty:
            raise ValueError(f"No song matching '{seed_name}' found.")

        if self.id_col:
            seed_id = matches.iloc[0][self.id_col]
            return self.recommend_by_seed_id(seed_id, k=k)

        idx = matches.index[0]
        _, indices = self.model.kneighbors(
            self.X_scaled[idx : idx + 1],
            n_neighbors=min(k + 1, len(self.df)),
        )
        rec_indices = [i for i in indices[0] if i != idx][:k]
        return self.df.iloc[rec_indices][self._output_cols()]

    def recommend_by_features(
        self, user_features: Dict[str, float], k: int = 10
    ) -> pd.DataFrame:
        vector = self.df[self.feature_cols].mean().copy()
        for feat, val in user_features.items():
            if feat in vector.index:
                vector[feat] = float(val)

        input_df = pd.DataFrame([vector], columns=self.feature_cols)
        input_scaled = self.scaler.transform(input_df)
        _, indices = self.model.kneighbors(input_scaled, n_neighbors=min(k, len(self.df)))
        return self.df.iloc[indices[0]][self._output_cols()]


def get_valid_unit_float(prompt: str) -> float:
    while True:
        try:
            val = float(input(prompt))
            if 0.0 <= val <= 1.0:
                return val
            print("  -> Please enter a number between 0.0 and 1.0.")
        except ValueError:
            print("  -> Invalid input. Please enter a numeric value.")


def print_recommendations(recs: pd.DataFrame, name_col: str = "song_name") -> None:
    print("\n" + "-" * 56)
    print(f"{'#':<4} {'Song Name':<32} {'Genre':<16}")
    print("-" * 56)
    for rank, (_, row) in enumerate(recs.iterrows(), start=1):
        raw_name = str(row[name_col]) if name_col in recs.columns else "Unknown"
        song_disp = (raw_name[:29] + "..") if len(raw_name) > 29 else raw_name
        genre_disp = str(row["genre"]) if "genre" in recs.columns else "N/A"
        print(f"{rank:<4} {song_disp:<32} {genre_disp:<16}")
    print("-" * 56 + "\n")


def run_cli(recommender: SpotifyRecommender) -> None:
    print("Welcome to the Spotify Recommender!")
    while True:
        print("\n" + "=" * 42)
        choice = (
            input(
                "How would you like to search for songs?\n"
                "  A: Enter Seed Song Name\n"
                "  B: Enter Song Characteristics (Mood/Energy)\n"
                "  Q: Quit\n"
                "Your input: "
            )
            .strip()
            .lower()
        )

        if choice == "q":
            print("\nGoodbye! Happy listening.")
            break
        if choice == "a":
            seed = input("Enter a song name: ").strip()
            try:
                recs = recommender.recommend_by_name(seed, k=10)
                print_recommendations(recs)
            except ValueError as err:
                print(f"\nError: {err}")
        elif choice == "b":
            print("\n=== Enter values (0.0 = Low, 1.0 = High) ===")
            user_inputs = {
                "energy": get_valid_unit_float("Energy (Intensity): "),
                "danceability": get_valid_unit_float("Danceability: "),
                "valence": get_valid_unit_float("Valence (Mood: 0=Sad, 1=Happy): "),
                "acousticness": get_valid_unit_float("Acousticness: "),
            }
            recs = recommender.recommend_by_features(user_inputs, k=10)
            print_recommendations(recs)
        else:
            print("\nInvalid input. Please choose A, B, or Q.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Spotify Song Recommender CLI")
    env_path = os.getenv("SPOTIFY_DATA_PATH")
    default_csv = Path(env_path) if env_path else DEFAULT_DATA_PATH
    parser.add_argument(
        "--data",
        type=Path,
        default=default_csv,
        help="Path to spotify_songs.csv (default: data/spotify_songs.csv)",
    )
    parser.add_argument(
        "--eval-genre",
        action="store_true",
        help="Run a baseline KNN genre classification accuracy check on startup",
    )
    args = parser.parse_args()

    df, feature_cols = load_and_clean_songs(args.data)
    if args.eval_genre:
        acc = evaluate_genre_classifier(df)
        if acc is not None:
            print(f"Baseline KNN Genre Classifier Accuracy: {acc:.2%}")

    recommender = SpotifyRecommender(df=df, feature_cols=feature_cols, n_neighbors=10)
    run_cli(recommender)


if __name__ == "__main__":
    main()