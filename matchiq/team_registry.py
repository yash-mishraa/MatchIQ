"""Dedicated national team registry classifying FIFA members, historical/defunct teams, and low-history teams."""

from __future__ import annotations

from typing import Any

import pandas as pd

from matchiq.config import MIN_HISTORY_MATCHES, TEAM_SNAPSHOTS_PATH

# Verified 211 current FIFA Member Associations (matching dataset canonical names).
FIFA_MEMBER_TEAMS: frozenset[str] = frozenset(
    {
        "Afghanistan", "Albania", "Algeria", "American Samoa", "Andorra", "Angola", "Anguilla",
        "Antigua and Barbuda", "Argentina", "Armenia", "Aruba", "Australia", "Austria", "Azerbaijan",
        "Bahamas", "Bahrain", "Bangladesh", "Barbados", "Belarus", "Belgium", "Belize", "Benin",
        "Bermuda", "Bhutan", "Bolivia", "Bosnia and Herzegovina", "Botswana", "Brazil",
        "British Virgin Islands", "Brunei", "Bulgaria", "Burkina Faso", "Burundi", "Cambodia",
        "Cameroon", "Canada", "Cape Verde", "Cayman Islands", "Central African Republic", "Chad",
        "Chile", "China", "Colombia", "Comoros", "Congo", "Cook Islands", "Costa Rica", "Croatia",
        "Cuba", "Curaçao", "Cyprus", "Czech Republic", "DR Congo", "Denmark", "Djibouti",
        "Dominica", "Dominican Republic", "Ecuador", "Egypt", "El Salvador", "England",
        "Equatorial Guinea", "Eritrea", "Estonia", "Eswatini", "Ethiopia", "Faroe Islands", "Fiji",
        "Finland", "France", "Gabon", "Gambia", "Georgia", "Germany", "Ghana", "Gibraltar",
        "Greece", "Grenada", "Guam", "Guatemala", "Guinea", "Guinea-Bissau", "Guyana", "Haiti",
        "Honduras", "Hong Kong", "Hungary", "Iceland", "India", "Indonesia", "Iran", "Iraq",
        "Israel", "Italy", "Ivory Coast", "Jamaica", "Japan", "Jordan", "Kazakhstan", "Kenya",
        "Kosovo", "Kuwait", "Kyrgyzstan", "Laos", "Latvia", "Lebanon", "Lesotho", "Liberia",
        "Libya", "Liechtenstein", "Lithuania", "Luxembourg", "Macau", "Madagascar", "Malawi",
        "Malaysia", "Maldives", "Mali", "Malta", "Mauritania", "Mauritius", "Mexico", "Moldova",
        "Mongolia", "Montenegro", "Montserrat", "Morocco", "Mozambique", "Myanmar", "Namibia",
        "Nepal", "Netherlands", "New Caledonia", "New Zealand", "Nicaragua", "Niger", "Nigeria",
        "North Korea", "North Macedonia", "Northern Ireland", "Norway", "Oman", "Pakistan",
        "Palestine", "Panama", "Papua New Guinea", "Paraguay", "Peru", "Philippines", "Poland",
        "Portugal", "Puerto Rico", "Qatar", "Republic of Ireland", "Romania", "Russia", "Rwanda",
        "Saint Kitts and Nevis", "Saint Lucia", "Saint Vincent and the Grenadines", "Samoa",
        "San Marino", "Saudi Arabia", "Scotland", "Senegal", "Serbia", "Seychelles",
        "Sierra Leone", "Singapore", "Slovakia", "Slovenia", "Solomon Islands", "Somalia",
        "South Africa", "South Korea", "South Sudan", "Spain", "Sri Lanka", "Sudan", "Suriname",
        "Sweden", "Switzerland", "Syria", "São Tomé and Príncipe", "Tahiti", "Taiwan",
        "Tajikistan", "Tanzania", "Thailand", "Timor-Leste", "Togo", "Tonga",
        "Trinidad and Tobago", "Tunisia", "Turkey", "Turkmenistan", "Turks and Caicos Islands",
        "Uganda", "Ukraine", "United Arab Emirates", "United States",
        "United States Virgin Islands", "Uruguay", "Uzbekistan", "Vanuatu", "Venezuela",
        "Vietnam", "Wales", "Yemen", "Zambia", "Zimbabwe",
    }
)

# Defunct / dissolved national teams retained in the dataset for historical analytics.
DEFUNCT_HISTORICAL_TEAMS: dict[str, str] = {
    "Czechoslovakia": "Dissolved 1993 (succeeded by Czech Republic and Slovakia)",
    "German DR": "Unified with Federal Republic of Germany in 1990",
    "Manchukuo": "Historical entity (1939–1942)",
    "North Vietnam": "Unified with Vietnam in 1976",
    "Saarland": "Rejoined Germany in 1957",
    "South Yemen": "Unified with Yemen in 1990",
    "Vietnam Republic": "Historical South Vietnam team (1956–1975)",
    "Yemen DPR": "Unified with Yemen in 1990",
    "Yugoslavia": "Dissolved 1992 (succeeded by Serbia, Croatia, Slovenia, etc.)",
}


class TeamRegistry:
    """Classifies all teams in MatchIQ snapshots by FIFA status, activity, and data sufficiency."""

    def __init__(self, snapshots_df: pd.DataFrame | None = None) -> None:
        df = snapshots_df.copy() if snapshots_df is not None else pd.read_csv(TEAM_SNAPSHOTS_PATH)
        records: list[dict[str, Any]] = []
        for row in df.itertuples(index=False):
            team = str(row.team)
            matches = int(row.matches_played)
            is_fifa = team in FIFA_MEMBER_TEAMS
            is_defunct = team in DEFUNCT_HISTORICAL_TEAMS
            sufficient = matches >= MIN_HISTORY_MATCHES

            if is_fifa:
                category = "active_fifa"
                status_label = "FIFA Member"
                note = "Verified FIFA Member Association"
            elif is_defunct:
                category = "defunct_historical"
                status_label = "Defunct / Historical"
                note = DEFUNCT_HISTORICAL_TEAMS[team]
            else:
                category = "non_fifa_regional"
                status_label = "Non-FIFA / Regional"
                note = "Non-FIFA association, territory, or regional selection"

            if not sufficient:
                note = f"{note}; insufficient history ({matches} < {MIN_HISTORY_MATCHES} matches)"

            records.append(
                {
                    "team": team,
                    "category": category,
                    "status_label": status_label,
                    "is_fifa_member": is_fifa,
                    "is_defunct": is_defunct,
                    "sufficient_history": sufficient,
                    "matches_played": matches,
                    "last_match_date": str(row.last_match_date),
                    "elo": float(row.elo),
                    "note": note,
                }
            )

        self.registry_df = pd.DataFrame(records)
        self._lookup = self.registry_df.set_index("team").to_dict(orient="index")

    def get_team_info(self, team: str) -> dict[str, Any]:
        """Return classification metadata for a canonical team name."""
        if team not in self._lookup:
            raise ValueError(f"Unsupported or unknown team: '{team}'.")
        return {"team": team, **self._lookup[team]}

    def get_selectable_teams(
        self,
        include_non_fifa: bool = False,
        include_defunct: bool = False,
        min_matches: int = MIN_HISTORY_MATCHES,
    ) -> list[str]:
        """Return teams matching selection criteria (defaults to verified active FIFA members)."""
        df = self.registry_df
        if not include_non_fifa:
            df = df[df["is_fifa_member"] | (include_defunct & df["is_defunct"])]
        if not include_defunct:
            df = df[~df["is_defunct"]]
        if min_matches > 0:
            df = df[df["matches_played"] >= min_matches]
        return sorted(df["team"].astype(str).tolist())

    def summary_counts(self) -> dict[str, int]:
        """Return counts by team registry category."""
        df = self.registry_df
        return {
            "total_teams": int(len(df)),
            "active_fifa": int((df["category"] == "active_fifa").sum()),
            "defunct_historical": int((df["category"] == "defunct_historical").sum()),
            "non_fifa_regional": int((df["category"] == "non_fifa_regional").sum()),
            "insufficient_history": int((~df["sufficient_history"]).sum()),
        }
