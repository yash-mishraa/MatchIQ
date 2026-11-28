"""Central configuration, paths, and authoritative feature schema for MatchIQ."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

RAW_RESULTS_PATH = RAW_DATA_DIR / "results.csv"
FALLBACK_RAW_RESULTS_PATH = ROOT_DIR / "results.csv"

CLEAN_MATCHES_PATH = PROCESSED_DATA_DIR / "matches_clean.csv"
FEATURES_DATA_PATH = PROCESSED_DATA_DIR / "matches_features.csv"
TEAM_SNAPSHOTS_PATH = PROCESSED_DATA_DIR / "team_snapshots.csv"
DATA_MANIFEST_PATH = PROCESSED_DATA_DIR / "data_manifest.json"

MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = MODELS_DIR / "evaluation_report.json"

# Single authoritative feature schema shared across training, evaluation, and inference.
FEATURE_COLUMNS: list[str] = [
    "home_elo",
    "away_elo",
    "elo_diff",
    "abs_elo_diff",
    "home_elo_win_prob",
    "home_elo_trend",
    "away_elo_trend",
    "home_form",
    "away_form",
    "form_diff",
    "neutral",
    "home_avg_goals_scored",
    "away_avg_goals_scored",
    "home_avg_goals_conceded",
    "away_avg_goals_conceded",
    "goal_attack_diff",
    "goal_defense_diff",
    "h2h_home_wins",
    "h2h_away_wins",
    "h2h_draws",
    "h2h_diff",
    "home_advantage",
    "away_advantage",
    "venue_diff",
]

OUTCOME_MAP: dict[int, str] = {0: "Home Win", 1: "Draw", 2: "Away Win"}

# Elo and rolling-window hyperparameters
ELO_INITIAL = 1500.0
ELO_K = 20.0
FORM_WINDOW = 5
GOALS_WINDOW = 10
VENUE_GOALS_WINDOW = 15
ELO_TREND_WINDOW = 5
MIN_HISTORY_MATCHES = 10
MODERN_FOOTBALL_START = "1990-01-01"
RECENCY_DECAY_RATE = 0.15
DEFAULT_DIXON_COLES_RHO = -0.10
MAX_SCORE_GOALS = 10

# Canonical team-name aliases (lowercased keys -> canonical dataset team name)
TEAM_ALIASES: dict[str, str] = {
    "usa": "United States",
    "us": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "korea republic": "South Korea",
    "republic of korea": "South Korea",
    "korea dpr": "North Korea",
    "cote d'ivoire": "Ivory Coast",
    "côte d'ivoire": "Ivory Coast",
    "czechia": "Czech Republic",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "cabo verde": "Cape Verde",
    "ir iran": "Iran",
    "islamic republic of iran": "Iran",
    "china pr": "China",
    "people's republic of china": "China",
    "chinese taipei": "Taiwan",
    "holland": "Netherlands",
    "the netherlands": "Netherlands",
    "ireland": "Republic of Ireland",
    "eire": "Republic of Ireland",
    "west germany": "Germany",
    "federal republic of germany": "Germany",
    "soviet union": "Russia",
    "ussr": "Russia",
    "burma": "Myanmar",
    "zaire": "DR Congo",
    "democratic republic of the congo": "DR Congo",
    "congo dr": "DR Congo",
    "swaziland": "Eswatini",
    "macedonia": "North Macedonia",
    "fyr macedonia": "North Macedonia",
    "ceylon": "Sri Lanka",
    "bosnia": "Bosnia and Herzegovina",
    "bosnia-herzegovina": "Bosnia and Herzegovina",
    "uae": "United Arab Emirates",
    "trinidad & tobago": "Trinidad and Tobago",
    "st. kitts and nevis": "Saint Kitts and Nevis",
    "st. lucia": "Saint Lucia",
    "st. vincent and the grenadines": "Saint Vincent and the Grenadines",
    "sao tome and principe": "São Tomé and Príncipe",
    "curacao": "Curaçao",
    "reunion": "Réunion",
}
