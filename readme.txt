SPOTIFY SONG RECOMMENDER (ML PROJECT)
=====================================

OVERVIEW
--------
This project builds a content-based music recommender using K-Nearest Neighbors
(NearestNeighbors with cosine distance) over standardized Spotify audio
features (such as danceability, energy, valence, acousticness, tempo, and
loudness). It also includes an optional KNN genre classification baseline.

PROJECT STRUCTURE
-----------------
spotify-recommender/
├── recommender.py      # Data cleaning, KNN recommender, optional genre check, CLI
├── requirements.txt    # Python dependencies
├── readme.txt          # Project documentation (this file)
└── data/
    └── spotify_songs.csv   # Dataset (place locally; check size before pushing)

SETUP & INSTALLATION
--------------------
1. Create and activate a virtual environment:
   python -m venv .venv
   source .venv/bin/activate        # macOS/Linux
   .venv\Scripts\activate           # Windows

2. Install dependencies:
   pip install -r requirements.txt

3. Place your dataset at data/spotify_songs.csv (or pass --data /path/to/file.csv).

USAGE
-----
Run the interactive recommender:
  python recommender.py

Run with a custom dataset path and optional genre classifier accuracy check:
  python recommender.py --data path/to/spotify_songs.csv --eval-genre

FEATURES
--------
- Search by song name (case-insensitive exact or partial match)
- Search by mood/energy characteristics (energy, danceability, valence, acousticness)
- StandardScaler normalization to prevent high-scale features (e.g., tempo, duration_ms)
  from dominating distance calculations

PLANNED IMPROVEMENTS
--------------------
- Exclude seed track IDs cleanly when multiple tracks share a name
- Multi-seed playlist/song recommendations
- Genre-filtered recommendations and evaluation metrics (e.g., Precision@K, diversity)
- Web interface (Streamlit or Gradio) and unit tests
