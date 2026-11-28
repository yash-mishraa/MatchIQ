# MatchIQ Dataset Documentation

## 1. Source & Licensing
- **Raw Dataset**: `data/raw/results.csv` (preserved copy of `results.csv`).
- **Provenance**: Senior men's international football match results matching Mart Jürisoo's *International football results from 1872 to 2026* public-domain compilation (`CC0 1.0 Universal`).
- **Scope**: Senior men's international matches only (including official FIFA/confederation tournaments, qualifiers, friendlies, and historical/regional selections present in the dataset). Does not include club matches, women's internationals, or youth competitions.

## 2. Raw Schema & Coverage
- **Raw Rows**: 50,093 rows across 9 columns (`date`, `home_team`, `away_team`, `home_score`, `away_score`, `tournament`, `city`, `country`, `neutral`).
- **Date Span**: `1872-11-30` to `2026-11-17` (all completed, including FIFA World Cup 2026 and November 2026 international windows).
- **Upstream Auto-Sync**: Maintained via `scripts/update_data.py` (fetching Mart Jürisoo's `martj42/international_results` upstream CSV or Kaggle CLI `--source kaggle`) and `.github/workflows/update-data.yml` (weekly Monday 06:00 UTC GitHub Actions sync).
- **Cleaning Pipeline (`matchiq/data_pipeline.py`)**:
  - Standardized team names and resolved aliases (`TEAM_ALIASES` in `matchiq/config.py`).
  - Parsed `neutral` flags into `{0, 1}`.
  - Removed **1** same-date `(date, home_team, away_team)` duplicate row (`1974-02-17 Tahiti vs New Caledonia`).
  - Final clean dataset: **50,092** completed matches, **337** unique teams, **227** tournaments.

## 3. Team Registry & Coverage (`matchiq/team_registry.py`)
The 337 canonical team entities in the dataset are explicitly classified into:
- **211 Verified Active FIFA Member Associations** (`active_fifa`): Cross-checked against FIFA's 211 member associations and World Cup / qualifier participation; minimum historical sample is 52 matches. Default UI selector prioritizes these 211 teams.
- **9 Defunct / Historical National Teams** (`defunct_historical`): `Czechoslovakia`, `German DR`, `Manchukuo`, `North Vietnam`, `Saarland`, `South Yemen`, `Vietnam Republic`, `Yemen DPR`, `Yugoslavia`. Retained for historical analytics and optional exploration with explicit warnings.
- **117 Non-FIFA / Regional / Territory Selections** (`non_fifa_regional`): Includes confederation associate members (e.g., `Guadeloupe`, `Martinique`, `French Guiana`, `Bonaire`, `Zanzibar`) and regional/microstate teams (`Catalonia`, `Basque Country`, `Greenland`, `Vatican City`, etc.).
- **Insufficient History (`< 10` matches)**: 56 teams (all within `non_fifa_regional` or defunct entities) trigger explicit low-history confidence warnings and are excluded from the default FIFA selector.

## 4. Processed Outputs (`data/processed/`)
- `matches_clean.csv`: Validated, deduplicated, chronologically sorted match log.
- `matches_features.csv`: Strictly causal pre-match feature matrix (24 authoritative features + priors).
- `team_snapshots.csv`: Post-match Elo (`K=20`), recent 5-match form, rolling goal averages, venue splits, and all-time W/D/L records per team.
- `data_manifest.json`: Machine-readable cleaning summary and schema metadata.

## 5. Available vs. Unavailable Statistics
- **Available**: Match dates, teams, full-time scores, tournament names, host city/country, neutral-venue indicator, derived Elo ratings, form, rolling goals, and H2H records.
- **Unavailable (Never Fabricated)**: Match-level possession, shots, shots on target, historical actual xG, cards, corners, player lineups, and injuries.
