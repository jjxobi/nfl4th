from pathlib import Path

import pandas as pd
import pytest

from nfl4th.data.ingest import (
    NFLVERSE_GAMES_URL,
    _fetch_schedules,
    _load_cached_seasons,
    load_schedules,
)


def _fake_fetch(calls):
    def fetch(seasons):
        calls.append(list(seasons))
        return pd.DataFrame(
            {
                "season": [s for s in seasons for _ in range(2)],
                "week": [1, 2] * len(seasons),
                "extra": ["x"] * (2 * len(seasons)),
            }
        )

    return fetch


def test_fetches_and_caches_missing_seasons(tmp_path: Path):
    calls = []
    result = _load_cached_seasons([2020, 2021], "pbp", _fake_fetch(calls), tmp_path)

    assert calls == [[2020, 2021]]
    assert (tmp_path / "pbp" / "2020.parquet").exists()
    assert (tmp_path / "pbp" / "2021.parquet").exists()
    assert sorted(result["season"].unique().tolist()) == [2020, 2021]


def test_reuses_cached_seasons_without_refetching(tmp_path: Path):
    calls = []
    _load_cached_seasons([2020], "pbp", _fake_fetch(calls), tmp_path)

    calls.clear()
    _load_cached_seasons([2020], "pbp", _fake_fetch(calls), tmp_path)

    assert calls == []


def test_only_fetches_missing_seasons(tmp_path: Path):
    calls = []
    _load_cached_seasons([2020], "pbp", _fake_fetch(calls), tmp_path)

    calls.clear()
    _load_cached_seasons([2020, 2021], "pbp", _fake_fetch(calls), tmp_path)

    assert calls == [[2021]]


def _fake_fetch_unavailable(unavailable_seasons, calls):
    def fetch(seasons):
        calls.append(list(seasons))
        available = [s for s in seasons if s not in unavailable_seasons]
        if not available:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "season": [s for s in available for _ in range(2)],
                "week": [1, 2] * len(available),
                "extra": ["x"] * (2 * len(available)),
            }
        )

    return fetch


def test_season_not_yet_published_is_skipped_without_caching(tmp_path: Path):
    calls = []
    result = _load_cached_seasons(
        [2020, 2026], "pbp", _fake_fetch_unavailable({2026}, calls), tmp_path
    )

    assert result["season"].unique().tolist() == [2020]
    assert (tmp_path / "pbp" / "2020.parquet").exists()
    assert not (tmp_path / "pbp" / "2026.parquet").exists()

    # A later call retries the unpublished season instead of trusting a cached miss.
    calls.clear()
    _load_cached_seasons([2020, 2026], "pbp", _fake_fetch_unavailable({2026}, calls), tmp_path)
    assert calls == [[2026]]


def test_only_unpublished_season_requested_returns_empty_frame(tmp_path: Path):
    calls = []
    result = _load_cached_seasons(
        [2026], "pbp", _fake_fetch_unavailable({2026}, calls), tmp_path, columns=["season", "week"]
    )

    assert result.empty
    assert list(result.columns) == ["season", "week"]
    assert not (tmp_path / "pbp" / "2026.parquet").exists()


def test_columns_restricts_both_cached_and_freshly_fetched_reads(tmp_path: Path):
    calls = []
    _load_cached_seasons([2020], "pbp", _fake_fetch(calls), tmp_path, columns=["season", "week"])

    cached_on_disk = pd.read_parquet(tmp_path / "pbp" / "2020.parquet")
    assert "extra" in cached_on_disk.columns

    calls.clear()
    result = _load_cached_seasons(
        [2020, 2021], "pbp", _fake_fetch(calls), tmp_path, columns=["season", "week"]
    )

    assert calls == [[2021]]
    assert list(result.columns) == ["season", "week"]


def _games_csv_stub(rows: dict) -> pd.DataFrame:
    def read_csv(url, *args, **kwargs):
        assert url == NFLVERSE_GAMES_URL
        return pd.DataFrame(rows)

    return read_csv


def test_fetch_schedules_keeps_only_the_requested_seasons(monkeypatch):
    monkeypatch.setattr(
        pd,
        "read_csv",
        _games_csv_stub(
            {
                "game_id": ["2024_01_A_B", "2025_01_A_B", "2026_01_A_B"],
                "season": [2024, 2025, 2026],
                "week": [1, 1, 1],
                "home_coach": ["Coach B"] * 3,
                "away_coach": ["Coach A"] * 3,
            }
        ),
    )

    result = _fetch_schedules([2025, 2026])

    assert result["season"].tolist() == [2025, 2026]


def test_fetch_schedules_reports_a_changed_upstream_file(monkeypatch):
    monkeypatch.setattr(
        pd,
        "read_csv",
        _games_csv_stub({"game_id": ["2025_01_A_B"], "season": [2025], "week": [1]}),
    )

    with pytest.raises(ValueError, match="home_coach"):
        _fetch_schedules([2025])


def test_load_schedules_caches_the_coach_columns_feature_building_needs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        pd,
        "read_csv",
        _games_csv_stub(
            {
                "game_id": ["2025_01_A_B"],
                "season": [2025],
                "week": [1],
                "home_coach": ["Coach B"],
                "away_coach": ["Coach A"],
            }
        ),
    )

    result = load_schedules([2025], cache_dir=tmp_path)

    assert result["home_coach"].tolist() == ["Coach B"]
    assert (tmp_path / "schedules" / "2025.parquet").exists()
