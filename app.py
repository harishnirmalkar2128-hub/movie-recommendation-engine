import html
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.recommend import get_top_n_recommendations, recommend_for_new_user


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


st.set_page_config(
    page_title="CineMatch — Neural Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# EXISTING DATA LOADERS (Unchanged Backend Logic)
# ==============================================================================


@st.cache_data(show_spinner=False)
def load_movie_metadata() -> pd.DataFrame:
    path = DATA_DIR / "movies_meta.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Movie metadata file was not found: {path}")

    movies = pd.read_csv(path)
    required_columns = {"movie_id", "title"}
    missing_columns = required_columns.difference(movies.columns)
    if missing_columns:
        raise ValueError(
            "movies_meta.csv is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    movies = movies.copy()
    movies["movie_id"] = movies["movie_id"].astype(int)
    movies["title"] = movies["title"].fillna("Unknown title")

    genre_columns = [
        column for column in movies.columns
        if column.startswith("genre_")
    ]

    def format_genres(row: pd.Series) -> str:
        genres = [
            column[len("genre_"):]
            for column in genre_columns
            if column != "genre_unknown" and int(row[column]) == 1
        ]
        return ", ".join(genres) if genres else "Unknown"

    movies["genres"] = movies.apply(format_genres, axis=1)
    return movies.drop_duplicates(subset=["movie_id"])


@st.cache_data(show_spinner=False)
def load_results_csv(filename: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / filename
    if not path.is_file():
        return None
    return pd.read_csv(path)


# ==============================================================================
# NEW UI / UX HELPERS & STYLING (Presentation Layer Only)
# ==============================================================================

_GENRE_GRADIENTS: dict[str, tuple[str, str, str]] = {
    "Action": ("#E50914", "#3A0D18", "🔥"),
    "Adventure": ("#F59E0B", "#2F1E09", "🧭"),
    "Animation": ("#EC4899", "#341029", "🎨"),
    "Children's": ("#38BDF8", "#0F293A", "🧸"),
    "Comedy": ("#FBBF24", "#33280B", "😄"),
    "Crime": ("#EF4444", "#2D1216", "🕵️"),
    "Documentary": ("#10B981", "#0C2B22", "🎥"),
    "Drama": ("#7C5CFF", "#1E163A", "🎭"),
    "Fantasy": ("#A855F7", "#2A153E", "✨"),
    "Film-Noir": ("#94A3B8", "#181C24", "🕶️"),
    "Horror": ("#DC2626", "#2A0B0F", "🕯️"),
    "Musical": ("#F472B6", "#351329", "🎵"),
    "Mystery": ("#6366F1", "#181A3B", "🔍"),
    "Romance": ("#FB7185", "#38121D", "❤️"),
    "Sci-Fi": ("#06B6D4", "#0C2B36", "🚀"),
    "Thriller": ("#E11D48", "#300D1B", "⚡"),
    "War": ("#D97706", "#2B1B0A", "🎖️"),
    "Western": ("#CA8A04", "#2B2009", "🤠"),
    "Unknown": ("#64748B", "#181C24", "🎞️"),
}


def inject_custom_css() -> None:
    """[UI Helper] Inject dark cinematic Netflix/Letterboxd CSS and typography."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700;800&display=swap');

:root {
    --cm-bg-primary: #0E0E12;
    --cm-bg-secondary: #121218;
    --cm-surface: rgba(22, 22, 31, 0.78);
    --cm-surface-solid: #16161F;
    --cm-border: rgba(255, 255, 255, 0.08);
    --cm-border-strong: rgba(229, 9, 20, 0.45);
    --cm-accent: #E50914;
    --cm-accent-soft: rgba(229, 9, 20, 0.16);
    --cm-violet: #7C5CFF;
    --cm-violet-soft: rgba(124, 92, 255, 0.16);
    --cm-text: #F5F5F7;
    --cm-muted: #A1A1B5;
    --cm-success: #22C55E;
}

/* Global App Canvas */
html, body, .stApp {
    background-color: var(--cm-bg-primary);
    color: var(--cm-text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-image:
        radial-gradient(circle at 12% 0%, rgba(229, 9, 20, 0.12) 0%, transparent 38%),
        radial-gradient(circle at 88% 8%, rgba(124, 92, 255, 0.10) 0%, transparent 36%);
}

/* Typography (preserve Streamlit icon fonts) */
h1, h2, h3, h4, .cm-hero-title, .cm-kpi-value, .cm-card-title {
    font-family: 'Poppins', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
}

p, li, label, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] {
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1280px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #121218 0%, #0C0C10 100%);
    border-right: 1px solid var(--cm-border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

.cm-sidebar-brand {
    background: linear-gradient(135deg, rgba(229, 9, 20, 0.20), rgba(124, 92, 255, 0.14));
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
}

.cm-sidebar-brand-title {
    font-family: 'Poppins', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0;
}

.cm-sidebar-brand-sub {
    font-size: 0.75rem;
    color: var(--cm-muted);
    margin-top: 0.2rem;
}

.cm-sidebar-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--cm-border);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    margin-top: 0.75rem;
    font-size: 0.82rem;
    color: var(--cm-muted);
    line-height: 1.5;
}

.cm-sidebar-card strong {
    color: var(--cm-text);
}

/* Hero Banner */
.cm-hero {
    position: relative;
    overflow: hidden;
    border-radius: 20px;
    padding: 2rem 2.25rem;
    margin-bottom: 1.5rem;
    background: linear-gradient(
        135deg,
        rgba(229, 9, 20, 0.22) 0%,
        rgba(20, 20, 29, 0.94) 48%,
        rgba(124, 92, 255, 0.20) 100%
    );
    border: 1px solid rgba(255, 255, 255, 0.10);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    backdrop-filter: blur(14px);
}

.cm-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #FFD7DA;
    background: rgba(229, 9, 20, 0.25);
    border: 1px solid rgba(229, 9, 20, 0.48);
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.75rem;
}

.cm-hero-title {
    font-size: clamp(1.65rem, 3vw, 2.45rem);
    font-weight: 800;
    color: #FFFFFF;
    margin: 0 0 0.45rem 0;
    line-height: 1.18;
}

.cm-hero-subtitle {
    font-size: 0.98rem;
    color: #D2D2E0;
    max-width: 780px;
    margin: 0;
    line-height: 1.55;
}

.cm-hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.15rem;
}

.cm-pill {
    font-size: 0.76rem;
    font-weight: 500;
    color: #E2E2EE;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 999px;
    padding: 0.25rem 0.72rem;
}

/* Tabs */
div[data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--cm-border);
    padding: 0.35rem;
    border-radius: 14px;
    margin-bottom: 1.25rem;
}

button[data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 0.55rem 1.05rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    color: var(--cm-muted) !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s ease;
}

button[data-baseweb="tab"]:hover {
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.05) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #FFFFFF !important;
    background: linear-gradient(135deg, #E50914 0%, #B80710 100%) !important;
    box-shadow: 0 6px 18px rgba(229, 9, 20, 0.32);
}

div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Section Headers & Dividers */
.cm-section-head {
    margin: 0.4rem 0 0.9rem 0;
}

.cm-section-title {
    font-family: 'Poppins', sans-serif;
    font-size: 1.28rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0;
}

.cm-section-sub {
    font-size: 0.9rem;
    color: var(--cm-muted);
    margin-top: 0.22rem;
}

.cm-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, rgba(229, 9, 20, 0.45), rgba(124, 92, 255, 0.25), transparent);
    margin: 1.6rem 0;
}

/* Glass Container Card */
.cm-glass-panel {
    background: var(--cm-surface);
    border: 1px solid var(--cm-border);
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.30);
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
}

/* Multiselect Pill Chips & Inputs */
div[data-baseweb="select"] > div {
    background-color: #161621 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 12px !important;
    min-height: 48px;
}

div[data-baseweb="select"] > div:focus-within {
    border-color: var(--cm-accent) !important;
    box-shadow: 0 0 0 2px rgba(229, 9, 20, 0.24) !important;
}

span[data-baseweb="tag"] {
    background: linear-gradient(135deg, rgba(229, 9, 20, 0.28), rgba(124, 92, 255, 0.22)) !important;
    border: 1px solid rgba(229, 9, 20, 0.55) !important;
    border-radius: 999px !important;
    color: #FFFFFF !important;
    padding: 0.2rem 0.55rem !important;
    font-weight: 500 !important;
}

/* Primary Buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #E50914 0%, #C20710 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 12px !important;
    padding: 0.62rem 1.4rem !important;
    font-weight: 600 !important;
    box-shadow: 0 10px 24px rgba(229, 9, 20, 0.30);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

div.stButton > button[kind="primary"]:hover:not(:disabled) {
    transform: translateY(-2px);
    box-shadow: 0 14px 28px rgba(229, 9, 20, 0.44);
}

div.stButton > button:disabled {
    opacity: 0.45 !important;
    box-shadow: none !important;
}

/* Selected 5-Slot Lineup Cards */
.cm-slot-card {
    background: rgba(24, 24, 34, 0.85);
    border: 1px solid rgba(229, 9, 20, 0.40);
    border-radius: 12px;
    padding: 0.72rem 0.8rem;
    min-height: 92px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
}

.cm-slot-empty {
    background: rgba(255, 255, 255, 0.02);
    border: 1px dashed rgba(255, 255, 255, 0.15);
    border-radius: 12px;
    padding: 0.72rem 0.8rem;
    min-height: 92px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    color: #71718A;
    font-size: 0.8rem;
    text-align: center;
}

.cm-slot-num {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #FF7A80;
    margin-bottom: 0.25rem;
}

.cm-slot-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: #FFFFFF;
    line-height: 1.28;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.cm-slot-genre {
    font-size: 0.7rem;
    color: var(--cm-muted);
    margin-top: 0.35rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Streaming Movie Recommendation Cards */
.cm-movie-card {
    background: linear-gradient(180deg, rgba(26, 26, 36, 0.92) 0%, rgba(16, 16, 23, 0.96) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.42);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    min-height: 315px;
}

.cm-movie-card:hover {
    transform: translateY(-6px);
    border-color: rgba(229, 9, 20, 0.65);
    box-shadow: 0 18px 36px rgba(229, 9, 20, 0.18), 0 12px 24px rgba(0, 0, 0, 0.55);
}

.cm-poster {
    position: relative;
    height: 148px;
    padding: 0.75rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    overflow: hidden;
}

.cm-poster::after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(0,0,0,0.08) 0%, rgba(14,14,18,0.82) 100%);
    pointer-events: none;
}

.cm-poster-top {
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
}

.cm-rank-badge {
    background: rgba(14, 14, 18, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
    font-family: 'Poppins', sans-serif;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
}

.cm-rank-top {
    background: linear-gradient(135deg, #E50914, #B80710);
    border-color: rgba(255, 255, 255, 0.28);
}

.cm-score-badge {
    background: rgba(124, 92, 255, 0.26);
    border: 1px solid rgba(124, 92, 255, 0.55);
    color: #EAE4FF;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
}

.cm-poster-center {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
}

.cm-poster-icon {
    font-size: 2.15rem;
    line-height: 1;
    filter: drop-shadow(0 4px 10px rgba(0, 0, 0, 0.6));
}

.cm-year-tag {
    font-size: 0.72rem;
    font-weight: 600;
    color: #D9D9E6;
    background: rgba(0, 0, 0, 0.52);
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 0.16rem 0.48rem;
    border-radius: 6px;
}

.cm-card-body {
    padding: 0.85rem 0.9rem 0.95rem 0.9rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
}

.cm-card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.32;
    margin-bottom: 0.65rem;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.cm-genre-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.32rem;
    margin-top: auto;
}

.cm-genre-pill {
    font-size: 0.69rem;
    font-weight: 500;
    color: #D0D0DF;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 999px;
    padding: 0.16rem 0.5rem;
}

/* KPI Metric Cards */
.cm-kpi-card {
    background: linear-gradient(160deg, rgba(24, 24, 34, 0.92) 0%, rgba(16, 16, 22, 0.96) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-top: 3px solid var(--kpi-accent, #E50914);
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.34);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    min-height: 146px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.cm-kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45);
}

.cm-kpi-card.is-highlighted {
    border-color: rgba(229, 9, 20, 0.45);
    box-shadow: 0 12px 30px rgba(229, 9, 20, 0.14);
}

.cm-kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}

.cm-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--cm-muted);
}

.cm-kpi-icon {
    font-size: 1.15rem;
}

.cm-kpi-value {
    font-size: 1.85rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0.35rem 0;
    font-variant-numeric: tabular-nums;
}

.cm-kpi-delta {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    width: fit-content;
}

.cm-delta-good {
    color: #86EFAC;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.32);
}

.cm-delta-neutral {
    color: #C7D2FE;
    background: rgba(124, 92, 255, 0.16);
    border: 1px solid rgba(124, 92, 255, 0.32);
}

/* Report / Pipeline Cards */
.cm-step-card {
    background: var(--cm-surface);
    border: 1px solid var(--cm-border);
    border-left: 3px solid var(--step-color, #7C5CFF);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    height: 100%;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.cm-step-tag {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #C4B5FD;
    margin-bottom: 0.35rem;
}

.cm-step-title {
    font-family: 'Poppins', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 0.4rem;
}

.cm-step-text {
    font-size: 0.88rem;
    color: #C9C9D8;
    line-height: 1.55;
    margin: 0;
}

/* DataFrames & Expanders */
div[data-testid="stDataFrame"],
div[data-testid="stExpander"] {
    border-radius: 14px !important;
    border: 1px solid var(--cm-border) !important;
    background: rgba(20, 20, 28, 0.75) !important;
}

/* t-SNE Image Frame */
.cm-image-frame {
    background: rgba(20, 20, 29, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 18px;
    padding: 1rem;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
}

/* Responsive Adjustments */
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        padding-top: 1rem;
    }
    .cm-hero {
        padding: 1.35rem 1.2rem;
        border-radius: 16px;
    }
    .cm-movie-card {
        min-height: auto;
    }
    .cm-kpi-value {
        font-size: 1.55rem;
    }
    button[data-baseweb="tab"] {
        padding: 0.45rem 0.7rem !important;
        font-size: 0.82rem !important;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header() -> None:
    """[UI Helper] Render the cinematic gradient hero banner."""
    st.markdown(
        """
<div class="cm-hero">
    <div class="cm-hero-badge">⚡ PyTorch Neural Collaborative Filtering • MovieLens 100K</div>
    <h1 class="cm-hero-title">🎬 CineMatch — Neural Movie Recommender</h1>
    <p class="cm-hero-subtitle">
        Personalized film discovery powered by learned 32-dimensional user &amp; movie embeddings,
        demographic age buckets, and multi-hot genre representations.
    </p>
    <div class="cm-hero-pills">
        <span class="cm-pill">🎯 Cold-Start 5-Movie Averaging</span>
        <span class="cm-pill">🧠 Implicit &amp; Explicit MLPs</span>
        <span class="cm-pill">📊 HR@10 &amp; NDCG@10 Benchmarks</span>
        <span class="cm-pill">🗺️ 2D t-SNE Embedding Map</span>
    </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_profile() -> tuple[str, int, str]:
    """[UI Helper] Render sidebar 'Your Profile / Settings' controls."""
    with st.sidebar:
        st.markdown(
            """
<div class="cm-sidebar-brand">
    <div class="cm-sidebar-brand-title">👤 Your Profile / Settings</div>
    <div class="cm-sidebar-brand-sub">Configure recommendation mode &amp; model view</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        profile_mode = st.radio(
            "🎭 Recommendation Mode",
            options=[
                "✨ New User (5 Favorites)",
                "🆔 Existing User Profile",
            ],
            index=0,
            help=(
                "Use 5 favorite movies for cold-start personalization, or inspect "
                "Top-10 unseen recommendations for an existing MovieLens user."
            ),
        )

        selected_user_id = st.number_input(
            "🪪 MovieLens User ID (1–943)",
            min_value=1,
            max_value=943,
            value=1,
            step=1,
            disabled=(profile_mode != "🆔 Existing User Profile"),
            help="Raw MovieLens user ID used when 'Existing User Profile' is active.",
        )

        model_variant = st.radio(
            "⚙️ Model Variant Focus",
            options=[
                "🧠 Implicit Neural (Top-10 Ranking)",
                "⭐ Explicit Neural (Rating RMSE)",
            ],
            index=0,
            help=(
                "Highlights the selected model family in Model Metrics. Top-10 "
                "inference uses the trained PyTorch Implicit Model (implicit_model.pt)."
            ),
        )

        st.markdown(
            """
<div class="cm-sidebar-card">
    <div><strong>Active Inference Engine</strong></div>
    <div>• Architecture: <code>MovieRecommenderNN</code></div>
    <div>• Embedding Dim: <code>32</code> (user &amp; movie)</div>
    <div>• Features: Age buckets + 19 genres</div>
    <div>• Filter: Unseen catalog items only</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    return profile_mode, int(selected_user_id), model_variant


def _extract_title_and_year(raw_title: str) -> tuple[str, str]:
    """[UI Helper] Split MovieLens 'Title (YYYY)' into clean title and year badge."""
    match = re.search(r"\((\d{4})\)\s*$", raw_title.strip())
    if match:
        year = match.group(1)
        clean_title = raw_title[: match.start()].strip()
        return clean_title or raw_title, year
    return raw_title, "Classic"


def render_selected_favorites_strip(
    selected_movie_ids: list[int],
    movies: pd.DataFrame,
) -> None:
    """[UI Helper] Render a 5-column visual lineup strip for picked favorites."""
    movie_map = {
        int(row.movie_id): (str(row.title), str(row.genres))
        for row in movies[["movie_id", "title", "genres"]].itertuples(index=False)
    }

    cols = st.columns(5)
    for idx in range(5):
        with cols[idx]:
            if idx < len(selected_movie_ids):
                mid = int(selected_movie_ids[idx])
                title, genres = movie_map.get(mid, (f"Movie {mid}", "Unknown"))
                safe_title = html.escape(title)
                safe_genres = html.escape(genres)
                st.markdown(
                    f"""
<div class="cm-slot-card">
    <div>
        <div class="cm-slot-num">Pick #{idx + 1}</div>
        <div class="cm-slot-title">{safe_title}</div>
    </div>
    <div class="cm-slot-genre">{safe_genres}</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
<div class="cm-slot-empty">
    <div style="font-weight:600; color:#8B8BA3;">Slot #{idx + 1}</div>
    <div>Select a movie above</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )


def render_movie_cards_grid(
    recommendations: pd.DataFrame,
    header_title: str = "Your Top 10 Recommendations",
) -> None:
    """[UI Helper] Render recommendation DataFrame as a responsive streaming card grid."""
    st.markdown(
        f"""
<div class="cm-section-head">
    <h3 class="cm-section-title">🍿 {html.escape(header_title)}</h3>
    <div class="cm-section-sub">Ranked by predicted neural match score across unseen catalog titles</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    records = recommendations.reset_index(drop=True)
    num_cols = 5
    for row_start in range(0, len(records), num_cols):
        row_slice = records.iloc[row_start : row_start + num_cols]
        cols = st.columns(num_cols)
        for offset, (_, item) in enumerate(row_slice.iterrows()):
            rank = row_start + offset + 1
            raw_title = str(item.get("title", "Unknown title"))
            clean_title, year = _extract_title_and_year(raw_title)
            genres_str = str(item.get("genres", "Unknown"))
            genre_list = [g.strip() for g in genres_str.split(",") if g.strip()]
            primary_genre = genre_list[0] if genre_list else "Unknown"
            score_val = float(item.get("score", 0.0))

            accent, dark_tone, icon = _GENRE_GRADIENTS.get(
                primary_genre,
                _GENRE_GRADIENTS["Unknown"],
            )
            rank_cls = "cm-rank-badge cm-rank-top" if rank <= 3 else "cm-rank-badge"
            genre_pills_html = "".join(
                f'<span class="cm-genre-pill">{html.escape(g)}</span>'
                for g in genre_list[:3]
            )
            if len(genre_list) > 3:
                genre_pills_html += f'<span class="cm-genre-pill">+{len(genre_list) - 3}</span>'

            with cols[offset]:
                st.markdown(
                    f"""
<div class="cm-movie-card">
    <div class="cm-poster" style="background: radial-gradient(circle at 80% 15%, {accent}66 0%, {dark_tone} 72%, #111118 100%);">
        <div class="cm-poster-top">
            <span class="{rank_cls}">#{rank}</span>
            <span class="cm-score-badge">Score {score_val:.3f}</span>
        </div>
        <div class="cm-poster-center">
            <span class="cm-poster-icon">{icon}</span>
            <span class="cm-year-tag">{html.escape(year)}</span>
        </div>
    </div>
    <div class="cm-card-body">
        <div class="cm-card-title" title="{html.escape(raw_title)}">{html.escape(clean_title)}</div>
        <div class="cm-genre-wrap">{genre_pills_html}</div>
    </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )


def _lookup_metric(
    metrics: pd.DataFrame,
    model_name: str,
    column: str,
) -> float | None:
    """[UI Helper] Safely extract a single scalar metric from results/metrics.csv."""
    if "baseline" not in metrics.columns or column not in metrics.columns:
        return None
    matched = metrics.loc[metrics["baseline"] == model_name, column]
    if matched.empty:
        return None
    return float(matched.iloc[0])


def render_kpi_cards(
    metrics: pd.DataFrame,
    model_variant: str = "🧠 Implicit Neural (Top-10 Ranking)",
) -> None:
    """[UI Helper] Render 4-column KPI cards with baseline deltas."""
    pop_rmse = _lookup_metric(metrics, "Popularity Ranking", "rmse")
    avg_rmse = _lookup_metric(metrics, "Average-Rating Predictor", "rmse")
    exp_rmse = _lookup_metric(metrics, "PyTorch Explicit Model", "rmse")
    imp_rmse = _lookup_metric(metrics, "PyTorch Implicit Model", "rmse")

    pop_hr = _lookup_metric(metrics, "Popularity Ranking", "hr_at_10")
    imp_hr = _lookup_metric(metrics, "PyTorch Implicit Model", "hr_at_10")

    pop_ndcg = _lookup_metric(metrics, "Popularity Ranking", "ndcg_at_10")
    imp_ndcg = _lookup_metric(metrics, "PyTorch Implicit Model", "ndcg_at_10")

    is_explicit_focus = "Explicit" in model_variant

    kpis = [
        {
            "label": "Explicit Rating RMSE",
            "value": f"{exp_rmse:.4f}" if exp_rmse is not None else "—",
            "delta": (
                f"{exp_rmse - avg_rmse:+.4f} vs Avg-Rating"
                if exp_rmse is not None and avg_rmse is not None
                else "Rating predictor"
            ),
            "delta_good": exp_rmse is not None and avg_rmse is not None and exp_rmse < avg_rmse,
            "accent": "#F59E0B",
            "icon": "⭐",
            "highlight": is_explicit_focus,
        },
        {
            "label": "Implicit Binary RMSE",
            "value": f"{imp_rmse:.4f}" if imp_rmse is not None else "—",
            "delta": (
                f"{imp_rmse - pop_rmse:+.4f} vs Popularity"
                if imp_rmse is not None and pop_rmse is not None
                else "Implicit classifier"
            ),
            "delta_good": imp_rmse is not None and pop_rmse is not None and imp_rmse < pop_rmse,
            "accent": "#38BDF8",
            "icon": "📉",
            "highlight": not is_explicit_focus,
        },
        {
            "label": "Hit-Rate @ 10 (Implicit)",
            "value": f"{imp_hr:.4f}" if imp_hr is not None else "—",
            "delta": (
                f"{imp_hr - pop_hr:+.4f} vs Popularity"
                if imp_hr is not None and pop_hr is not None
                else "Top-10 Hit Rate"
            ),
            "delta_good": imp_hr is not None and pop_hr is not None and imp_hr > pop_hr,
            "accent": "#E50914",
            "icon": "🎯",
            "highlight": not is_explicit_focus,
        },
        {
            "label": "NDCG @ 10 (Implicit)",
            "value": f"{imp_ndcg:.4f}" if imp_ndcg is not None else "—",
            "delta": (
                f"{imp_ndcg - pop_ndcg:+.4f} vs Popularity"
                if imp_ndcg is not None and pop_ndcg is not None
                else "Ranking quality"
            ),
            "delta_good": imp_ndcg is not None and pop_ndcg is not None and imp_ndcg > pop_ndcg,
            "accent": "#7C5CFF",
            "icon": "🏆",
            "highlight": not is_explicit_focus,
        },
    ]

    cols = st.columns(4)
    for idx, card in enumerate(kpis):
        delta_cls = "cm-delta-good" if card["delta_good"] else "cm-delta-neutral"
        hl_cls = " is-highlighted" if card["highlight"] else ""
        with cols[idx]:
            st.markdown(
                f"""
<div class="cm-kpi-card{hl_cls}" style="--kpi-accent: {card['accent']};">
    <div class="cm-kpi-top">
        <span class="cm-kpi-label">{html.escape(card['label'])}</span>
        <span class="cm-kpi-icon">{card['icon']}</span>
    </div>
    <div class="cm-kpi-value">{html.escape(card['value'])}</div>
    <span class="cm-kpi-delta {delta_cls}">{html.escape(card['delta'])}</span>
</div>
                """,
                unsafe_allow_html=True,
            )


def render_metrics_charts(
    metrics: pd.DataFrame,
    ablation: pd.DataFrame | None,
) -> None:
    """[UI Helper] Render dark-themed Altair charts for model & ablation metrics."""
    palette_domain = [
        "Popularity Ranking",
        "Average-Rating Predictor",
        "PyTorch Explicit Model",
        "PyTorch Implicit Model",
    ]
    palette_range = ["#64748B", "#38BDF8", "#F59E0B", "#E50914"]

    col_left, col_right = st.columns(2)

    with col_left:
        if {"baseline", "hr_at_10", "ndcg_at_10"}.issubset(metrics.columns):
            ranking_long = metrics.melt(
                id_vars=["baseline"],
                value_vars=["hr_at_10", "ndcg_at_10"],
                var_name="Metric",
                value_name="Score",
            )
            ranking_long["Metric"] = ranking_long["Metric"].map(
                {"hr_at_10": "Hit-Rate@10", "ndcg_at_10": "NDCG@10"}
            )
            ranking_chart = (
                alt.Chart(ranking_long)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0, labelColor="#E2E2EE")),
                    xOffset=alt.XOffset("baseline:N"),
                    y=alt.Y("Score:Q", title="Score (higher is better)", axis=alt.Axis(gridColor="#242432", labelColor="#A1A1B5", titleColor="#D2D2E0")),
                    color=alt.Color(
                        "baseline:N",
                        title="Model",
                        scale=alt.Scale(domain=palette_domain, range=palette_range),
                        legend=alt.Legend(orient="bottom", columns=2, labelColor="#D2D2E0", titleColor="#F5F5F7"),
                    ),
                    tooltip=[
                        alt.Tooltip("baseline:N", title="Model"),
                        alt.Tooltip("Metric:N", title="Metric"),
                        alt.Tooltip("Score:Q", title="Score", format=".4f"),
                    ],
                )
                .properties(
                    title=alt.Title("Ranking Metrics: Baselines vs Neural Models", color="#F5F5F7", fontSize=15),
                    height=320,
                    background="transparent",
                )
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(ranking_chart, width="stretch", theme=None)

    with col_right:
        if {"baseline", "rmse"}.issubset(metrics.columns):
            rmse_chart = (
                alt.Chart(metrics)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=42)
                .encode(
                    x=alt.X(
                        "baseline:N",
                        sort=alt.EncodingSortField(field="rmse", order="ascending"),
                        title=None,
                        axis=alt.Axis(labelAngle=-15, labelColor="#E2E2EE"),
                    ),
                    y=alt.Y("rmse:Q", title="RMSE (lower is better)", axis=alt.Axis(gridColor="#242432", labelColor="#A1A1B5", titleColor="#D2D2E0")),
                    color=alt.Color(
                        "baseline:N",
                        scale=alt.Scale(domain=palette_domain, range=palette_range),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("baseline:N", title="Model"),
                        alt.Tooltip("rmse:Q", title="RMSE", format=".4f"),
                    ],
                )
                .properties(
                    title=alt.Title("Error Comparison (RMSE)", color="#F5F5F7", fontSize=15),
                    height=320,
                    background="transparent",
                )
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(rmse_chart, width="stretch", theme=None)

    if ablation is not None and not ablation.empty:
        required_ablation = {"Embedding Size", "Regularization", "HR@10", "NDCG@10"}
        if required_ablation.issubset(ablation.columns):
            ablation_long = ablation.melt(
                id_vars=["Embedding Size", "Regularization"],
                value_vars=["HR@10", "NDCG@10"],
                var_name="Metric",
                value_name="Value",
            )
            ablation_chart = (
                alt.Chart(ablation_long)
                .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.6)
                .encode(
                    x=alt.X("Embedding Size:O", title="Embedding Dimension", axis=alt.Axis(labelAngle=0, labelColor="#E2E2EE", titleColor="#D2D2E0")),
                    y=alt.Y("Value:Q", title="Ranking Score", axis=alt.Axis(gridColor="#242432", labelColor="#A1A1B5", titleColor="#D2D2E0")),
                    color=alt.Color(
                        "Regularization:N",
                        title="Regularization",
                        scale=alt.Scale(range=["#E50914", "#7C5CFF"]),
                        legend=alt.Legend(orient="bottom", labelColor="#D2D2E0", titleColor="#F5F5F7"),
                    ),
                    strokeDash=alt.StrokeDash(
                        "Metric:N",
                        title="Metric",
                        legend=alt.Legend(orient="bottom", labelColor="#D2D2E0", titleColor="#F5F5F7"),
                    ),
                    tooltip=[
                        alt.Tooltip("Embedding Size:O", title="Embedding Dim"),
                        alt.Tooltip("Regularization:N", title="Regularization"),
                        alt.Tooltip("Metric:N", title="Metric"),
                        alt.Tooltip("Value:Q", title="Score", format=".4f"),
                    ],
                )
                .properties(
                    title=alt.Title("Embedding Size & Regularization Ablation", color="#F5F5F7", fontSize=15),
                    height=300,
                    background="transparent",
                )
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(ablation_chart, width="stretch", theme=None)


def render_report_tab() -> None:
    """[UI Helper] Render the Cold-Start & Popularity-Bias report tab."""
    st.markdown(
        """
<div class="cm-section-head">
    <h3 class="cm-section-title">❄️ How Cold-Start Recommendations Work</h3>
    <div class="cm-section-sub">Generating personalized Top-10 predictions for a brand-new user with zero rating history</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    step_cols = st.columns(3)
    steps = [
        {
            "tag": "Step 01 • Taste Seed",
            "title": "Select 5 Favorite Movies",
            "text": (
                "A new user has no learned user embedding vector. Instead, the app collects "
                "five distinct MovieLens movie IDs representing the user's taste profile."
            ),
            "color": "#E50914",
        },
        {
            "tag": "Step 02 • Embedding Averaging",
            "title": "Synthesize User Vector",
            "text": (
                "The neural network looks up the learned 32-dim embeddings of those five "
                "movies and averages them (mean pooling) into a temporary preference vector, "
                "paired with the average training-user age-bucket vector."
            ),
            "color": "#7C5CFF",
        },
        {
            "tag": "Step 03 • Catalog Scoring",
            "title": "Rank Unseen Candidates",
            "text": (
                "Every unseen catalog movie is concatenated with the temporary user vector, "
                "age vector, and multi-hot genre vector, then scored via the trained MLP + "
                "sigmoid layer to return the Top-10 unseen titles."
            ),
            "color": "#38BDF8",
        },
    ]

    for col, step in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""
<div class="cm-step-card" style="--step-color: {step['color']};">
    <div class="cm-step-tag">{html.escape(step['tag'])}</div>
    <div class="cm-step-title">{html.escape(step['title'])}</div>
    <p class="cm-step-text">{html.escape(step['text'])}</p>
</div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="cm-divider">', unsafe_allow_html=True)

    st.markdown(
        """
<div class="cm-section-head">
    <h3 class="cm-section-title">📈 Popularity Bias &amp; Model Trade-Offs</h3>
    <div class="cm-section-sub">Why ranking accuracy differs across popularity, explicit rating, and implicit neural objectives</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    bias_col1, bias_col2 = st.columns(2)
    with bias_col1:
        st.markdown(
            """
<div class="cm-glass-panel">
    <div class="cm-step-tag" style="color:#FF7A80;">Observation • The Popularity Baseline</div>
    <div class="cm-step-title">Why Popularity Ranking Scores HR@10 = 0.0827</div>
    <p class="cm-step-text">
        In MovieLens 100K, interaction volume is heavily skewed toward blockbuster hits.
        Because Popularity Ranking recommends the most-watched unseen films globally, it
        naturally achieves a competitive Hit-Rate@10 (0.0827) and NDCG@10 (0.0438) without
        modeling personal taste — at the cost of ignoring niche genres and long-tail films.
    </p>
</div>
            """,
            unsafe_allow_html=True,
        )

    with bias_col2:
        st.markdown(
            """
<div class="cm-glass-panel">
    <div class="cm-step-tag" style="color:#C4B5FD;">Neural Advantage • Implicit Ranking</div>
    <div class="cm-step-title">Why Implicit Neural Beats Explicit &amp; Popularity</div>
    <p class="cm-step-text">
        The PyTorch Explicit Model minimizes rating RMSE (1.0283 vs 1.0979 Avg-Rating),
        yet ranks poorly (HR@10 = 0.0201) because rating regression lacks negative
        examples of unchosen items. Training the PyTorch Implicit Model with 4:1 negative
        sampling aligns the loss directly with Top-K retrieval, lifting HR@10 to 0.1029
        and NDCG@10 to 0.0523 while adapting to each user's embedding neighborhood.
    </p>
</div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div class="cm-glass-panel">
    <div class="cm-step-tag" style="color:#7DD3FC;">Mitigation Strategies • Looking Ahead</div>
    <div class="cm-step-title">Balancing Relevance &amp; Long-Tail Discovery</div>
    <p class="cm-step-text">
        Even implicit neural collaborative filtering inherits exposure bias from training logs.
        Common production mitigations include inverse-propensity weighting during training,
        diversity-aware re-ranking (MMR) on Top-N candidates, and hybrid content encoders for
        brand-new movies with zero historical interactions.
    </p>
</div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# EXISTING TAB RENDERERS (Preserved Function Names, Signatures & Backend Calls)
# ==============================================================================


def render_metrics_tab() -> None:
    st.markdown(
        """
<div class="cm-section-head">
    <h3 class="cm-section-title">📊 Model Performance &amp; Baselines</h3>
    <div class="cm-section-sub">Results recorded by the baseline and neural-network training scripts.</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_results_csv("metrics.csv")
    ablation = load_results_csv("ablation_table.csv")

    if metrics is None:
        st.info("No results/metrics.csv file found yet. Run the baseline or training script first.")
    elif metrics.empty:
        st.info("results/metrics.csv exists but contains no metric rows.")
    else:
        model_variant = st.session_state.get(
            "ui_model_variant",
            "🧠 Implicit Neural (Top-10 Ranking)",
        )
        render_kpi_cards(metrics, model_variant=model_variant)
        st.markdown('<hr class="cm-divider">', unsafe_allow_html=True)
        render_metrics_charts(metrics, ablation)

        with st.expander("📋 View Full Benchmark Table (metrics.csv)", expanded=False):
            st.dataframe(
                metrics,
                hide_index=True,
                width="stretch",
            )

    st.markdown('<hr class="cm-divider">', unsafe_allow_html=True)

    st.markdown(
        """
<div class="cm-section-head">
    <h3 class="cm-section-title">🧪 Embedding &amp; Regularization Experiments</h3>
    <div class="cm-section-sub">Ablation results compare embedding sizes 8, 16, 32, and 64 with and without dropout and weight decay.</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    if ablation is None:
        st.info(
            "No results/ablation_table.csv file found yet. "
            "Run src/experiments.py to generate it."
        )
    elif ablation.empty:
        st.info("results/ablation_table.csv exists but contains no experiment rows.")
    else:
        st.dataframe(
            ablation,
            hide_index=True,
            width="stretch",
        )


def render_recommender_tab() -> None:
    profile_mode = st.session_state.get("ui_profile_mode", "✨ New User (5 Favorites)")
    selected_user_id = int(st.session_state.get("ui_selected_user_id", 1))

    if profile_mode == "🆔 Existing User Profile":
        st.markdown(
            f"""
<div class="cm-section-head">
    <h3 class="cm-section-title">🆔 Recommendations for MovieLens User #{selected_user_id}</h3>
    <div class="cm-section-sub">Scored from the user's learned 32-dim embedding and age bucket across all unseen movies.</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        get_user_recs = st.button(
            f"Get Top-10 for User #{selected_user_id}",
            type="primary",
        )

        if get_user_recs:
            try:
                with st.spinner("Scoring unseen movies for this user..."):
                    user_recs = get_top_n_recommendations(
                        user_id=selected_user_id,
                        n=10,
                    )
                st.session_state["ui_user_recommendations"] = user_recs
                st.session_state["ui_user_recommendations_id"] = selected_user_id
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                st.error(f"Could not generate recommendations: {exc}")

        user_recs = st.session_state.get("ui_user_recommendations")
        cached_uid = st.session_state.get("ui_user_recommendations_id")
        if user_recs is not None and cached_uid == selected_user_id and not user_recs.empty:
            render_movie_cards_grid(
                user_recs,
                header_title=f"Top 10 Unseen Picks for User #{selected_user_id}",
            )
            display_columns = [
                column for column in ["title", "genres", "score"]
                if column in user_recs.columns
            ]
            display = user_recs[display_columns].rename(
                columns={
                    "title": "Movie",
                    "genres": "Genres",
                    "score": "Match score",
                }
            )
            with st.expander("📋 View tabular results", expanded=False):
                st.dataframe(
                    display,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Match score": st.column_config.NumberColumn(
                            "Match score",
                            format="%.3f",
                        )
                    },
                )
        elif user_recs is not None and cached_uid == selected_user_id:
            st.info("No unseen recommendations were available for this user.")
        else:
            st.info(
                f"Click **Get Top-10 for User #{selected_user_id}** above, or switch to "
                "**New User (5 Favorites)** in the sidebar."
            )
        return

    st.markdown(
        """
<div class="cm-section-head">
    <h3 class="cm-section-title">🎯 Tell us five movies you like</h3>
    <div class="cm-section-sub">Choose five favorites and the model will recommend ten other movies based on their learned movie embeddings.</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    try:
        movies = load_movie_metadata()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(str(exc))
        return

    movie_lookup = {
        int(row.movie_id): (
            f"{row.title} — {row.genres} (ID: {int(row.movie_id)})"
        )
        for row in movies[["movie_id", "title", "genres"]].itertuples(index=False)
    }
    movie_ids = sorted(movie_lookup)

    selected_movie_ids = st.multiselect(
        "Favorite movies",
        options=movie_ids,
        format_func=lambda movie_id: movie_lookup[int(movie_id)],
        max_selections=5,
        placeholder="Search by title, genre, or ID (pick 5)...",
        help="Select exactly five movies to create a cold-start recommendation profile.",
    )

    render_selected_favorites_strip(selected_movie_ids, movies)

    if (
        "recommendation_favorites" in st.session_state
        and st.session_state["recommendation_favorites"] != selected_movie_ids
    ):
        st.session_state.pop("recommendation_favorites", None)
        st.session_state.pop("recommendations", None)

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    cta_col, status_col = st.columns([1.2, 2.8])
    with cta_col:
        get_recommendations = st.button(
            "Get Recommendations",
            type="primary",
            disabled=len(selected_movie_ids) != 5,
            width="stretch",
        )
    with status_col:
        if len(selected_movie_ids) != 5:
            st.caption(
                f"🎬 {len(selected_movie_ids)}/5 selected — choose "
                f"{5 - len(selected_movie_ids)} more movie(s) to unlock Top-10 predictions."
            )
        else:
            st.caption("✅ 5/5 favorites locked in — ready to generate your Top-10 catalog.")

    if get_recommendations:
        try:
            with st.spinner("Finding movies you may enjoy..."):
                recommendations = recommend_for_new_user(
                    favorite_movie_ids=[int(movie_id) for movie_id in selected_movie_ids],
                    n=10,
                )
            st.session_state["recommendation_favorites"] = list(selected_movie_ids)
            st.session_state["recommendations"] = recommendations
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            st.error(f"Could not generate recommendations: {exc}")

    recommendations = st.session_state.get("recommendations")
    if recommendations is not None and not recommendations.empty:
        st.markdown('<hr class="cm-divider">', unsafe_allow_html=True)
        render_movie_cards_grid(recommendations, header_title="Your Top 10")
        display_columns = [
            column for column in ["title", "genres", "score"]
            if column in recommendations.columns
        ]
        display = recommendations[display_columns].rename(
            columns={
                "title": "Movie",
                "genres": "Genres",
                "score": "Match score",
            }
        )
        with st.expander("📋 View exact Top-10 score table", expanded=False):
            st.dataframe(
                display,
                hide_index=True,
                width="stretch",
                column_config={
                    "Match score": st.column_config.NumberColumn(
                        "Match score",
                        format="%.3f",
                    )
                },
            )
    elif recommendations is not None:
        st.info("No unseen recommendations were available for those favorites.")


def render_tsne_tab() -> None:
    st.markdown(
        """
<div class="cm-section-head">
    <h3 class="cm-section-title">🗺️ Movie Embedding Map (2D t-SNE)</h3>
    <div class="cm-section-sub">Two-dimensional projection of learned neural movie embeddings colored by primary genre.</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="cm-glass-panel">
    <p class="cm-step-text">
        Each point represents a movie, positioned using a two-dimensional t-SNE projection
        of the neural network's learned movie embeddings. Colors indicate each movie's
        primary genre. Nearby points can reflect similar interaction patterns and genre
        features; the visualization is an exploratory projection, not a guarantee that
        every genre forms a separate cluster.
    </p>
</div>
        """,
        unsafe_allow_html=True,
    )

    image_path = RESULTS_DIR / "tsne_movies.png"
    if image_path.is_file():
        st.markdown('<div class="cm-image-frame">', unsafe_allow_html=True)
        st.image(
            str(image_path),
            caption="Movie embeddings projected with t-SNE and colored by primary genre.",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info(
            "No t-SNE plot found. Run src/experiments.py to create "
            "results/tsne_movies.png."
        )


# ==============================================================================
# APP ENTRYPOINT (Presentation Layer Composition)
# ==============================================================================

inject_custom_css()
profile_mode, selected_user_id, model_variant = render_sidebar_profile()
st.session_state["ui_profile_mode"] = profile_mode
st.session_state["ui_selected_user_id"] = selected_user_id
st.session_state["ui_model_variant"] = model_variant

render_hero_header()

recommender_tab, metrics_tab, tsne_tab, report_tab = st.tabs(
    [
        "Recommendations",
        "Model Metrics",
        "Embeddings (t-SNE)",
        "Report & Cold-Start",
    ]
)

with recommender_tab:
    render_recommender_tab()

with metrics_tab:
    render_metrics_tab()

with tsne_tab:
    render_tsne_tab()

with report_tab:
    render_report_tab()
