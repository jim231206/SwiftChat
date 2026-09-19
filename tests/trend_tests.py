"""Regression tests for chronological trend computation and presentation."""

import pandas as pd

from metrics import metric_trend
from responsegenerator import generate_natural_response


def _sample_data():
    rows = []
    for album, release, values in (
        ("First", "2010-01-01", [0.2, 0.4, 0.6, 0.8, 1.0]),
        ("Too Small", "2015-01-01", [0.9, 0.9, 0.9, 0.9]),
        ("Second", "2020-01-01", [0.4, 0.5, 0.6, 0.7, 0.8]),
    ):
        for index, value in enumerate(values):
            rows.append({
                "album_name": album,
                "album_release": release,
                "track_name": f"{album} {index}",
                "track_release": release,
                "energy": value,
            })
    return pd.DataFrame(rows)


def run_trend_tests():
    data = _sample_data()
    album_result = metric_trend(data, "energy", "album")
    year_result = metric_trend(data, "energy", "year")
    query = {"operation": "trend", "target_type": "album", "metrics": ["energy"], "group_by": "album"}
    year_query = {"operation": "trend", "target_type": "album", "metrics": ["energy"], "group_by": "year"}

    tests = [
        ("Album trend excludes groups below five tracks", lambda: album_result["album_name"].tolist() == ["First", "Second"]),
        ("Album trend is chronological", lambda: album_result["release_year"].tolist() == [2010, 2020]),
        ("Album trend computes averages", lambda: album_result["energy"].round(3).tolist() == [0.6, 0.6]),
        ("Year trend is chronological", lambda: year_result["year"].tolist() == [2010, 2015, 2020]),
        ("Year trend keeps all matching songs", lambda: year_result["energy"].round(3).tolist() == [0.6, 0.9, 0.6]),
        ("Trend response preserves endpoints", lambda: generate_natural_response("Show energy trend", query, album_result, use_ai=False) == "Average energy remained unchanged overall from First (0.600) to Second (0.600)."),
        ("Year response formats years as integers", lambda: "2010.0" not in generate_natural_response("Show energy by year", year_query, year_result, use_ai=False)),
    ]

    passed = 0
    print("\nTrend regression tests\n")
    for name, test in tests:
        try:
            success = bool(test())
        except Exception as error:
            success = False
            print(f"FAIL  {name}")
            print(f"      {type(error).__name__}: {error}")
        else:
            print(f"{'PASS' if success else 'FAIL'}  {name}")
        passed += int(success)
    print(f"\n{passed}/{len(tests)} trend tests passed.")
    return passed == len(tests)
