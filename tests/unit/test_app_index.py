"""Unit tests for the rapidfuzz-backed AppIndex."""

from __future__ import annotations

from opendive_os.app_index import AppIndex, AppMatch, normalize_app_term
from opendive_os.base import AppEntry


def _sample_entries() -> list[AppEntry]:
    return [
        AppEntry(
            name="Brave Browser",
            path="/Applications/Brave Browser.app",
            bundle_id="com.brave.Browser",
            aliases=("brave",),
        ),
        AppEntry(
            name="Visual Studio Code",
            path="/Applications/Visual Studio Code.app",
            bundle_id="com.microsoft.VSCode",
            aliases=("vscode", "code", "vs code"),
        ),
        AppEntry(
            name="Google Chrome",
            path="/Applications/Google Chrome.app",
            bundle_id="com.google.Chrome",
            aliases=("chrome",),
        ),
        AppEntry(
            name="Safari",
            path="/System/Applications/Safari.app",
            bundle_id="com.apple.Safari",
        ),
        AppEntry(
            name="Spotify",
            path="/Applications/Spotify.app",
            bundle_id="com.spotify.client",
        ),
        AppEntry(
            name="Firefox",
            path="/Applications/Firefox.app",
            bundle_id="org.mozilla.firefox",
        ),
        AppEntry(
            name="Terminal",
            path="/System/Applications/Utilities/Terminal.app",
            bundle_id="com.apple.Terminal",
        ),
        AppEntry(
            name="TV",
            path="/System/Applications/TV.app",
            bundle_id="com.apple.TV",
        ),
    ]


def test_normalize_app_term_strips_whitespace_case_and_dot_app() -> None:
    assert normalize_app_term("  Brave   Browser.app ") == "brave browser"
    assert normalize_app_term("Safari.APP") == "safari"
    assert normalize_app_term("   ") == ""


def test_exact_name_and_alias_matches_return_100() -> None:
    index = AppIndex(_sample_entries())

    exact_name = index.match("  safari  ")
    assert isinstance(exact_name, AppMatch)
    assert exact_name.entry.name == "Safari"
    assert exact_name.score == 100.0
    assert exact_name.matched_term == "Safari"

    exact_dot_app = index.match("Safari.app")
    assert exact_dot_app is not None
    assert exact_dot_app.entry.name == "Safari"
    assert exact_dot_app.score == 100.0

    exact_alias = index.match("VSCODE")
    assert exact_alias is not None
    assert exact_alias.entry.name == "Visual Studio Code"
    assert exact_alias.score == 100.0
    assert exact_alias.matched_term == "vscode"

    exact_short = index.match("tv")
    assert exact_short is not None
    assert exact_short.entry.name == "TV"
    assert exact_short.score == 100.0


def test_suffix_normalization_matches_brave_without_prepopulated_aliases() -> None:
    index = AppIndex(
        [
            AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app"),
            AppEntry(name="Safari", path="/System/Applications/Safari.app"),
        ]
    )

    hit = index.match("Brave")
    assert hit is not None
    assert hit.entry.name == "Brave Browser"
    assert hit.score >= 88.0

    hit_dot_app = index.match("Brave.app")
    assert hit_dot_app is not None
    assert hit_dot_app.entry.name == "Brave Browser"
    assert hit_dot_app.score >= 88.0

    hit_query_suffix = index.match("Safari Browser")
    assert hit_query_suffix is not None
    assert hit_query_suffix.entry.name == "Safari"
    assert hit_query_suffix.score >= 88.0


def test_exact_primary_name_beats_suffix_stripped_collision() -> None:
    index = AppIndex(
        [
            AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app"),
            AppEntry(name="Brave", path="/Applications/Brave.app"),
        ]
    )

    hit = index.match("Brave")
    assert hit is not None
    assert hit.entry.name == "Brave"
    assert hit.score == 100.0


def test_fuzzy_matches_typos_and_rejects_noise() -> None:
    index = AppIndex(_sample_entries())

    spot = index.match("Spotfy")
    assert spot is not None
    assert spot.entry.name == "Spotify"
    assert spot.score >= 88.0

    fox = index.match("Firefx")
    assert fox is not None
    assert fox.entry.name == "Firefox"
    assert fox.score >= 88.0

    term = index.match("Termnal")
    assert term is not None
    assert term.entry.name == "Terminal"
    assert term.score >= 88.0

    assert index.match("xyzzy-nonexistent") is None
    assert index.match("") is None
    assert index.match("   ") is None


def test_short_queries_do_not_trigger_false_partial_fuzzy_matches() -> None:
    index = AppIndex(_sample_entries())

    assert index.match("a") is None
    assert index.match("fi") is None
    assert index.match("sa") is None


def test_min_score_threshold_is_enforced() -> None:
    index = AppIndex(_sample_entries())

    assert index.match("Spotfy", min_score=99.0) is None
    hit = index.match("Spotfy", min_score=85.0)
    assert hit is not None
    assert hit.entry.name == "Spotify"


def test_refresh_replaces_entries_and_names_returns_deduplicated_keyterms() -> None:
    index = AppIndex()
    assert len(index) == 0
    assert index.names() == []
    assert index.match("Safari") is None

    index.refresh(
        [
            AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app", aliases=("brave", "Brave")),
            AppEntry(name="Safari", path="/System/Applications/Safari.app", aliases=("safari",)),
        ]
    )
    assert len(index) == 2
    assert index.names() == ["Brave Browser", "brave", "Safari"]

    index.refresh([AppEntry(name="Notes", path="/System/Applications/Notes.app")])
    assert len(index) == 1
    assert index.match("Brave") is None
    notes = index.match("notes")
    assert notes is not None
    assert notes.entry.name == "Notes"
