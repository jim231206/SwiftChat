"""Regression tests for grounded natural-language response generation."""

import pandas as pd

import responsegenerator
from responsegenerator import generate_natural_response


FIT_RESULT = pd.DataFrame([
    {"album_name": "folklore", "valence": 0.588},
    {"album_name": "evermore", "valence": 0.624},
])
FIT_QUERY = {
    "operation": "fit", "target_type": "album",
    "metrics": ["valence"], "order": "min",
}

SIMILAR_RESULT = pd.DataFrame([
    {"track_name": "Elizabeth Taylor", "similarity_distance": 0.16},
    {"track_name": "Honey", "similarity_distance": 0.23},
])
SIMILAR_QUERY = {
    "operation": "find_similar", "target_type": "song", "target": "Opalite",
    "metrics": ["valence"],
}

COMPARE_RESULT = {
    "Fearless": {"songs": 19, "valence": 0.661, "energy": 0.353},
    "Speak Now (Taylor's Version)": {"songs": 22, "valence": 0.754, "energy": 0.346},
}
COMPARE_QUERY = {
    "operation": "compare", "target_type": "album",
    "property": None, "relation": "none",
}


def _with_model_answer(content, question, query, result):
    original = responsegenerator.ollama.chat
    responsegenerator.ollama.chat = lambda **kwargs: {"message": {"content": content}}
    try:
        return generate_natural_response(question, query, result)
    finally:
        responsegenerator.ollama.chat = original


def _with_model_error(question, query, result):
    original = responsegenerator.ollama.chat
    responsegenerator.ollama.chat = lambda **kwargs: (_ for _ in ()).throw(ConnectionError("offline"))
    try:
        return generate_natural_response(question, query, result)
    finally:
        responsegenerator.ollama.chat = original


def run_response_tests():
    tests = []

    tests.append((
        "Fallback fit preserves ranking order",
        lambda: generate_natural_response("Rank the albums", FIT_QUERY, FIT_RESULT, use_ai=False).index("folklore")
        < generate_natural_response("Rank the albums", FIT_QUERY, FIT_RESULT, use_ai=False).index("evermore"),
    ))
    tests.append((
        "Wrong Yes/No polarity is rejected",
        lambda: _with_model_answer("No. folklore is not first.", "Is folklore the saddest album?", FIT_QUERY, FIT_RESULT).startswith("Yes."),
    ))
    tests.append((
        "Correct Yes/No polarity is accepted",
        lambda: _with_model_answer(
            "Yes. folklore ranks first, ahead of evermore.",
            "Is folklore the saddest album?",
            FIT_QUERY,
            FIT_RESULT,
        ) == "Yes. folklore ranks first, ahead of evermore.",
    ))
    tests.append((
        "Missing ranked result is rejected",
        lambda: "evermore" in _with_model_answer("folklore ranks first.", "Rank the albums", FIT_QUERY, FIT_RESULT),
    ))
    tests.append((
        "False no-data similarity answer is rejected",
        lambda: "Elizabeth Taylor" in _with_model_answer("No similar songs are available.", "Find songs similar to Opalite", SIMILAR_QUERY, SIMILAR_RESULT),
    ))
    tests.append((
        "Similarity fallback includes every result",
        lambda: all(name in generate_natural_response("Find similar songs", SIMILAR_QUERY, SIMILAR_RESULT, use_ai=False) for name in ("Elizabeth Taylor", "Honey")),
    ))
    tests.append((
        "Arbitrary comparison winner is rejected",
        lambda: "takes the lead" not in _with_model_answer("Speak Now takes the lead.", "Compare the albums", COMPARE_QUERY, COMPARE_RESULT).casefold(),
    ))
    tests.append((
        "Instruction-echo preamble is removed",
        lambda: not _with_model_answer("Here is a natural language version:\n\nYes. folklore ranks first.", "Is folklore the saddest album?", FIT_QUERY, FIT_RESULT).casefold().startswith("here is"),
    ))
    tests.append((
        "Ollama failure uses deterministic fallback",
        lambda: "folklore" in _with_model_error("Rank the albums", FIT_QUERY, FIT_RESULT),
    ))
    tests.append((
        "Empty model response uses deterministic fallback",
        lambda: "folklore" in _with_model_answer("", "Rank the albums", FIT_QUERY, FIT_RESULT),
    ))

    passed = 0
    print("\nResponse regression tests\n")
    for name, test in tests:
        try:
            success = bool(test())
        except Exception as error:
            success = False
            detail = str(error)
        else:
            detail = ""
        if success:
            passed += 1
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}")
            if detail:
                print(f"      {detail}")
    print(f"\n{passed}/{len(tests)} response tests passed.")
    return passed == len(tests)
