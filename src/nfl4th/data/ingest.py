from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import nfl_data_py as nfl
import pandas as pd

DEFAULT_CACHE_DIR = Path("data/raw")

# nfl_data_py's import_schedules reads http://www.habitatring.com/games.csv, which
# began returning 404 in November 2026 after that host dropped the file. Version
# 0.3.3 is the package's last release, from September 2024, so no upgrade carries a
# working URL. nflverse publishes the same file, with the same 46 columns, in its
# nfldata repository, so read it from there instead.
NFLVERSE_GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

# _load_cached_seasons needs season to split the fetch by year and week to sort it;
# attach_coach needs the rest. A fetch that comes back without one of these would
# otherwise fail later, inside feature building, with no mention of the download.
SCHEDULE_COLUMNS_USED = ("game_id", "season", "week", "home_coach", "away_coach")

# Real play by play data ships close to 400 columns; build_feature_table only
# ever reads these. Restricting reads to this list, both from the parquet
# cache and from a freshly fetched frame, cuts peak memory for a multi-season
# load by more than an order of magnitude, since parquet only deserializes
# the columns actually requested.
PBP_COLUMNS = [
    "game_id",
    "season",
    "week",
    "play_id",
    "down",
    "penalty",
    "play_type",
    "posteam",
    "home_team",
    "ydstogo",
    "yardline_100",
    "score_differential",
    "game_seconds_remaining",
    "qtr",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "fourth_down_converted",
    "wpa",
    "fixed_drive_result",
]


def _load_cached_seasons(
    seasons: list[int],
    subdir: str,
    fetch_fn: Callable[[list[int]], pd.DataFrame],
    cache_dir: Path,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    cache_subdir = cache_dir / subdir
    cache_subdir.mkdir(parents=True, exist_ok=True)

    frames = []
    missing_seasons = []
    for season in seasons:
        season_path = cache_subdir / f"{season}.parquet"
        if season_path.exists():
            frames.append(pd.read_parquet(season_path, columns=columns))
        else:
            missing_seasons.append(season)

    if missing_seasons:
        fetched = fetch_fn(missing_seasons)
        fetched_seasons = set(fetched["season"]) if "season" in fetched.columns else set()
        for season in missing_seasons:
            if season not in fetched_seasons:
                # Not published upstream yet (e.g. the current season before its
                # first game). Skip without caching, so the next call retries the
                # fetch instead of locking in an empty result once real data ships.
                continue
            season_df = fetched[fetched["season"] == season]
            season_df.to_parquet(cache_subdir / f"{season}.parquet")
            frames.append(season_df[columns] if columns is not None else season_df)

    if not frames:
        return pd.DataFrame(columns=columns) if columns is not None else pd.DataFrame()

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["season", "week"])
        .reset_index(drop=True)
    )


def load_pbp(seasons: list[int], cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    return _load_cached_seasons(seasons, "pbp", nfl.import_pbp_data, cache_dir, columns=PBP_COLUMNS)


def _fetch_schedules(seasons: list[int]) -> pd.DataFrame:
    games = pd.read_csv(NFLVERSE_GAMES_URL)

    absent = [column for column in SCHEDULE_COLUMNS_USED if column not in games.columns]
    if absent:
        raise ValueError(
            f"{NFLVERSE_GAMES_URL} no longer has the columns {absent}. The upstream "
            f"schedule file changed shape, so the coach lookup in build_features needs "
            f"updating to match it."
        )

    return games[games["season"].isin(seasons)].reset_index(drop=True)


def load_schedules(seasons: list[int], cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    return _load_cached_seasons(seasons, "schedules", _fetch_schedules, cache_dir)
