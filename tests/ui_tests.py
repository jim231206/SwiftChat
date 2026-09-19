"""Headless regression tests for the UI analysis adapter."""

import pandas as pd

from ui import AnalysisEngine, BUTTON_COLORS
from genaiparser import validate_genai_query
from main import run_query


def run_ui_tests():
    parsed_query = {
        "operation": "fit", "target_type": "song", "target": None,
        "target1": None, "target2": None, "metrics": ["energy"],
        "order": "max", "group_by": None, "property": None,
        "relation": "none", "number": 1,
        "filters": {"album": None, "start_year": None, "end_year": None,
                    "single_year": None, "after_year": None, "before_year": None},
    }
    result = pd.DataFrame([{
        "track_name": "Style", "album_name": "1989",
        "track_release": "2014-10-27", "energy": 0.8,
    }])
    def fake_runner(query):
        print("track_name  album_name  energy")
        print("Style       1989        0.8")
        return result

    engine = AnalysisEngine(
        parser=lambda question: dict(parsed_query),
        runner=fake_runner,
        responder=lambda question, query, data: "Style is the result.",
    )

    tests = []
    output = engine.analyze("Which song is the most energetic?")
    context_was_stored = engine.context.focus_song == "Style" and engine.context.focus_album == "1989"
    tests.append(("Engine returns successful output", lambda: output.success))
    tests.append(("UI hides detected query details", lambda: "Detected operation" not in output.text))
    tests.append(("Engine includes natural answer", lambda: "Style is the result." in output.text))
    tests.append(("Engine separates numerical details", lambda: "energy" in output.details and "0.8" in output.details))
    tests.append(("Color picker contains 12 choices", lambda: len(BUTTON_COLORS) == 12))
    tests.append(("Every color has a name and hex code", lambda: all(name and code.startswith("#") and len(code) == 7 for name, code in BUTTON_COLORS)))
    midnights_query = validate_genai_query({}, "What are the top 7 saddest songs from Midnights?")
    midnights_result = run_query(midnights_query)
    tests.append((
        "Midnights ranking never leaks songs from other albums",
        lambda: (
            midnights_query["filters"]["album"] == "Midnights"
            and len(midnights_result) == 7
            and midnights_result["album_name"].eq("Midnights").all()
        ),
    ))
    tests.append(("Engine stores result context", lambda: context_was_stored))
    engine.clear()
    context_was_cleared = engine.context.last_query is None
    tests.append(("Clear resets conversation context", lambda: context_was_cleared))

    passed = 0
    print("\nUI adapter regression tests\n")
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
    print(f"\n{passed}/{len(tests)} UI adapter tests passed.")
    return passed == len(tests)
