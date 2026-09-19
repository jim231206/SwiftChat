"""Regression tests for deterministic follow-up resolution."""

import pandas as pd

from conversation import ConversationContext


def _album_context(metric="valence", order="min"):
    context = ConversationContext()
    query = {"operation": "fit", "target_type": "album", "metrics": [metric], "order": order}
    context.update(query, pd.DataFrame([{"album_name": "folklore", metric: 0.5}]))
    return context


def run_conversation_tests():
    cases = [
        ("Album follow-up inherits target type", _album_context(), "What about the quietest?", "Which album is the quietest?"),
        ("Pronoun resolves to real result album", _album_context(), "Show me songs from it", "Show me saddest songs from folklore"),
        ("That-album phrase resolves", _album_context("energy", "max"), "Show tracks from that album", "Show most energetic tracks from folklore"),
        ("Explicit follow-up metric is not inherited", _album_context(), "Show happy songs from it", "Show happy songs from folklore"),
        ("Possessive singular track scopes to album", _album_context(), "Which is its happiest track?", "Which is the happiest track from folklore?"),
        ("Possessive plural songs preserve count", _album_context(), "Show three of its quietest songs!", "Show three of the quietest songs from folklore!"),
        ("Possessive wording preserves a new metric", _album_context("energy", "max"), "Name its shortest song", "Name the shortest song from folklore"),
        ("Unrelated standalone question stays unchanged", _album_context(), "Which song is the longest?", "Which song is the longest?"),
    ]

    similarity = ConversationContext()
    similarity.update(
        {"operation": "find_similar", "target_type": "song", "target": "Style", "metrics": ["energy"], "order": None},
        pd.DataFrame([{"track_name": "Delicate", "album_name": "reputation"}]),
    )
    cases.extend([
        ("Similarity pronoun resolves to target song", similarity, "Find songs similar to it", "Find songs similar to Style"),
        ("That-song phrase resolves", similarity, "Find songs like that song", "Find songs like Style"),
        ("Metric-only refinement is parsed before inheritance", similarity, "only based on tempo?", "only based on tempo?"),
        ("Using refinement is not wording-expanded", similarity, "using valence and acousticness", "using valence and acousticness"),
    ])

    filtered_similarity = ConversationContext()
    filtered_similarity.update(
        {"operation": "find_similar", "target_type": "song", "target": "Style", "metrics": ["energy"], "order": None, "number": 3, "filters": {"album": "folklore", "single_year": None, "start_year": None, "end_year": None, "after_year": None, "before_year": None}},
        pd.DataFrame([{"track_name": "cardigan", "album_name": "folklore"}]),
    )
    cases.append(("Filter context is not wording-expanded", filtered_similarity, "and based on danceability", "and based on danceability"))

    empty = ConversationContext()
    cases.append(("No context leaves input unchanged", empty, "What about the quietest?", "What about the quietest?"))

    passed = 0
    print("\nConversation regression tests\n")
    for name, context, question, expected in cases:
        actual, _ = context.resolve(question)
        if actual == expected:
            passed += 1
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}")
            print(f"      expected {expected!r}, got {actual!r}")
    print(f"\n{passed}/{len(cases)} conversation tests passed.")

    completion_cases = [
        (
            "After-year slot refines previous similarity",
            similarity,
            {"operation": "unknown", "target_type": "song", "metrics": [], "order": None, "number": 5, "filters": {"album": None, "start_year": None, "end_year": None, "single_year": None, "after_year": 2021, "before_year": None}},
            "after 2021",
            {"operation": "find_similar", "target": "Style", "metrics": ["energy"], "filters.after_year": 2021},
        ),
        (
            "Partial metric replaces similarity dimensions",
            similarity,
            {"operation": "unknown", "target_type": "song", "metrics": ["acousticness"], "order": None, "number": 5, "filters": {}},
            "based on acousticness?",
            {"operation": "find_similar", "target": "Style", "metrics": ["acousticness"]},
        ),
        (
            "New time filter replaces old time filter",
            filtered_similarity,
            {"operation": "unknown", "metrics": [], "filters": {"after_year": 2020}},
            "after 2020",
            {"filters.album": "folklore", "filters.after_year": 2020, "filters.single_year": None},
        ),
        (
            "Complete query never inherits history",
            similarity,
            {"operation": "fit", "target_type": "song", "metrics": ["valence"], "order": "min", "filters": {}},
            "Show sad songs",
            {"operation": "fit", "metrics": ["valence"]},
        ),
    ]

    completion_passed = 0
    print("\nQuery inheritance tests\n")
    for name, context, partial, question, expected in completion_cases:
        completed, _ = context.complete_query(partial, question)
        failures = []
        for key, expected_value in expected.items():
            actual = completed
            for part in key.split("."):
                actual = actual[part]
            if actual != expected_value:
                failures.append(f"{key}: expected {expected_value!r}, got {actual!r}")
        if failures:
            print(f"FAIL  {name}")
            for failure in failures:
                print(f"      {failure}")
        else:
            completion_passed += 1
            print(f"PASS  {name}")
    print(f"\n{completion_passed}/{len(completion_cases)} query inheritance tests passed.")
    return passed == len(cases) and completion_passed == len(completion_cases)
