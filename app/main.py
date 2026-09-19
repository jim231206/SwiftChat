from pathlib import Path
import json
import re

import pandas as pd
import ollama

from config import (
    df,
    COMPARISON_PROPERTIES,
    SONG_COMPARISON_PROPERTIES,
    album_aliases
)

from metrics import (
    filter_songs,
    top_metric_songs,
    top_metric_albums,
    metric_trend,
    compare_albums,
    compare_songs,
    execute_comparison,
    find_similar_songs
)

from genaiparser import (
    ask_genai
)

from responsegenerator import (
    generate_natural_response
)

from conversation import ConversationContext


# ============================================================
# PRINT DETECTED INFORMATION
# ============================================================

def print_detected_information(query):

    print(
        "Detected operation:",
        query.get("operation")
    )

    if query.get("target_type"):

        print(
            "Detected target type:",
            query["target_type"]
        )

    if query.get("target"):

        print(
            "Detected target:",
            query["target"]
        )

    if query.get("target1"):

        print(
            "Detected first target:",
            query["target1"]
        )

    if query.get("target2"):

        print(
            "Detected second target:",
            query["target2"]
        )

    metrics = query.get(
        "metrics"
    )

    if metrics:

        print(
            "Detected metric:",
            metrics
        )

    order = query.get(
        "order"
    )

    if order:

        print(
            "Direction:",
            order
        )

    if query.get("group_by"):
        print("Group by:", query["group_by"])

    property_name = query.get(
        "property"
    )

    if property_name:

        print(
            "Detected property:",
            property_name
        )

    relation = query.get(
        "relation",
        "none"
    )

    if relation != "none":

        print(
            "Detected relation:",
            relation
        )

    filters = query.get(
        "filters",
        {}
    )

    if filters.get("album"):

        print(
            "Detected album filter:",
            filters["album"]
        )

    if (
        filters.get("start_year") is not None
        and
        filters.get("end_year") is not None
    ):

        print(
            "Detected year range:",
            f"{filters['start_year']}-"
            f"{filters['end_year']}"
        )

    elif filters.get("single_year") is not None:

        print(
            "Detected year:",
            filters["single_year"]
        )

    elif filters.get("after_year") is not None:

        print(
            "Detected after year:",
            filters["after_year"]
        )

    elif filters.get("before_year") is not None:

        print(
            "Detected before year:",
            filters["before_year"]
        )

    print(
        "Number of results:",
        query.get(
            "number",
            5
        )
    )


# ============================================================
# RUN QUERY
# ============================================================

def run_query(query):

    operation = query.get(
        "operation"
    )

    # ========================================================
    # TREND
    # ========================================================

    if operation == "trend":
        filters = query.get("filters", {})
        songs = filter_songs(
            df,
            album=filters.get("album"),
            start_year=filters.get("start_year"),
            end_year=filters.get("end_year"),
            single_year=filters.get("single_year"),
            after_year=filters.get("after_year"),
            before_year=filters.get("before_year"),
        )
        metrics = query.get("metrics") or []
        if not metrics:
            print("The AI could not identify the trend metric.")
            return None
        result = metric_trend(songs, metrics[0], query.get("group_by", "album"))
        if result.empty:
            print("No data matched the trend query.")
            return None
        print()
        print(f"{metrics[0].capitalize()} trend by {query.get('group_by', 'album')}:")
        print()
        print(result.to_string(index=False))
        return result

    # ========================================================
    # FIT
    # ========================================================

    if operation == "fit":

        filters = query.get(
            "filters",
            {}
        )

        songs = filter_songs(
            df,

            album=filters.get(
                "album"
            ),

            start_year=filters.get(
                "start_year"
            ),

            end_year=filters.get(
                "end_year"
            ),

            single_year=filters.get(
                "single_year"
            ),

            after_year=filters.get(
                "after_year"
            ),

            before_year=filters.get(
                "before_year"
            )
        )

        metrics = query.get(
            "metrics"
        )

        if isinstance(
            metrics,
            str
        ):

            metrics = [
                metrics
            ]

        if not metrics:

            print(
                "The AI could not identify "
                "the metric."
            )

            return None

        metric = metrics[0]

        order = query.get(
            "order"
        )

        if order not in [
            "min",
            "max"
        ]:

            print(
                "The AI could not identify "
                "the direction."
            )

            return None

        if songs.empty:

            print(
                "No songs matched "
                "the filters."
            )

            return None

        number = query.get(
            "number",
            5
        )

        # ====================================================
        # ALBUM ANALYSIS
        # ====================================================

        if query.get(
            "target_type"
        ) == "album":

            result = top_metric_albums(
                songs,
                metric,
                order,
                number
            )

            print()

            if order == "min":

                print(
                    f"Lowest average {metric} albums:"
                )

            else:

                print(
                    f"Highest average {metric} albums:"
                )

            print()

            print(
                result.to_string(
                    index=False
                )
            )

            return result

        # ====================================================
        # SONG ANALYSIS
        # ====================================================

        result = top_metric_songs(
            songs,
            metric,
            order,
            number
        )

        print()

        if order == "min":

            print(
                f"Lowest {metric} songs:"
            )

        else:

            print(
                f"Highest {metric} songs:"
            )

        print()

        print(
            result.to_string(
                index=False
            )
        )

        return result

    # ========================================================
    # COMPARE
    # ========================================================

    if operation == "compare":

        target_type = query.get(
            "target_type"
        )

        first = query.get(
            "target1"
        )

        second = query.get(
            "target2"
        )

        if (
            not first
            or
            not second
        ):

            print(
                "Could not identify "
                "both items to compare."
            )

            return None

        # ====================================================
        # ALBUM COMPARISON
        # ====================================================

        if target_type == "album":

            comparison = compare_albums(
                df,
                first,
                second
            )

        # ====================================================
        # SONG COMPARISON
        # ====================================================

        else:

            comparison = compare_songs(
                df,
                first,
                second
            )

        if comparison is None:

            print(
                "Could not find both "
                "items in the dataset."
            )

            return None

        property_name = query.get(
            "property"
        )

        relation = query.get(
            "relation",
            "none"
        )

        if property_name:

            execute_comparison(
                comparison,
                property_name,
                relation
            )

        else:

            print(
                "Comparison:"
            )

            for item, values in comparison.items():

                print()

                print(
                    item
                )

                for key, value in values.items():

                    print(
                        f"  {key}: {value}"
                    )

        return comparison

    # ========================================================
    # FIND SIMILAR
    # ========================================================

    if operation == "find_similar":

        target_type = query.get(
            "target_type"
        )

        target = query.get(
            "target"
        )

        if (
            target_type != "song"
            or
            not target
        ):

            print(
                "Could not identify "
                "the target song."
            )

            return None

        filters = query.get(
            "filters",
            {}
        )

        candidates = filter_songs(
            df,

            album=filters.get(
                "album"
            ),

            start_year=filters.get(
                "start_year"
            ),

            end_year=filters.get(
                "end_year"
            ),

            single_year=filters.get(
                "single_year"
            ),

            after_year=filters.get(
                "after_year"
            ),

            before_year=filters.get(
                "before_year"
            )
        )

        if candidates.empty:

            print(
                "No songs matched "
                "the filters."
            )

            return None

        metrics = query.get(
            "metrics"
        )

        if isinstance(
            metrics,
            str
        ):

            metrics = [
                metrics
            ]

        if not metrics:

            metrics = [
                "valence",
                "energy",
                "danceability",
                "acousticness"
            ]

        result = find_similar_songs(
            candidates,
            target,
            metrics,
            query.get(
                "number",
                5
            ),
            target_data=df
        )

        if result is None:

            print(
                "Could not find "
                "the target song."
            )

            return None

        print()

        print(
            f"Songs similar to {target}:"
        )

        print()

        print(
            result.to_string(
                index=False
            )
        )

        return result

    # ========================================================
    # UNKNOWN OPERATION
    # ========================================================

    print(
        "Unknown operation."
    )

    return None


# ============================================================
# PARSER TESTING
# ============================================================

def run_parser_tests():

    import sys

    app_folder = Path(
        __file__
    ).resolve().parent

    project_folder = app_folder.parent
    tests_folder = project_folder / "tests"

    if str(project_folder) not in sys.path:
        sys.path.insert(0, str(project_folder))

    if str(app_folder) not in sys.path:

        sys.path.insert(
            0,
            str(app_folder)
        )

    try:

        from tests.parser_tests import (
            run_parser_tests as execute_tests
        )

    except ImportError as error:

        print(
            "Could not load parser_tests.py."
        )

        print(
            f"Error: {error}"
        )

        print()

        print(
            "Expected file:"
        )

        print(
            tests_folder / "parser_tests.py"
        )

        return

    print()

    print(
        "=========================================="
    )

    print(
        "             PARSER TESTING"
    )

    print(
        "=========================================="
    )

    print()

    execute_tests()

    try:
        from tests.response_tests import run_response_tests
        run_response_tests()
    except ImportError as error:
        print()
        print("Could not load response_tests.py.")
        print(f"Error: {error}")

    try:
        from tests.conversation_tests import run_conversation_tests
        run_conversation_tests()
    except ImportError as error:
        print()
        print("Could not load conversation_tests.py.")
        print(f"Error: {error}")

    try:
        from tests.trend_tests import run_trend_tests
        run_trend_tests()
    except ImportError as error:
        print()
        print("Could not load trend_tests.py.")
        print(f"Error: {error}")

    try:
        from tests.ui_tests import run_ui_tests
        run_ui_tests()
    except ImportError as error:
        print()
        print("Could not load ui_tests.py.")
        print(f"Error: {error}")


# ============================================================
# MAIN
# ============================================================

def main():

    print()

    print(
        "=========================================="
    )

    print(
        "       Taylor Swift Data Analyst"
    )

    print(
        "=========================================="
    )

    print()

    print(
        "Choose mode:"
    )

    print(
        "1. GenAI"
    )

    print(
        "2. Parser Testing"
    )

    print()

    mode = input(
        "Mode: "
    ).strip()

    # ========================================================
    # PARSER TESTING
    # ========================================================

    if mode == "2":

        run_parser_tests()

        return

    # ========================================================
    # INVALID MODE
    # ========================================================

    if mode != "1":

        print()

        print(
            "Invalid mode."
        )

        return

    context = ConversationContext()
    question_number = 0
    print()
    print("You can ask follow-up questions. Type help for commands.")

    while True:
        try:
            prompt = "Ask a question: " if question_number == 0 else "Follow-up: "
            question = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        command = question.casefold()
        if command in {"exit", "quit"}:
            print("Goodbye.")
            return
        if command == "new":
            context.reset()
            question_number = 0
            print("Conversation memory cleared.\n")
            continue
        if command == "help":
            print("Ask another question, or use: new, help, exit, quit.\n")
            continue
        if not question:
            continue

        standalone_question, used_context = context.resolve(question)
        print()
        if used_context:
            print(f"Interpreted follow-up as: {standalone_question}")
            print()
        print("Using local GenAI (Llama 3.2)...")
        print()

        query = ask_genai(standalone_question)
        if query is None:
            print("The GenAI model returned an invalid query.")
            print("Try the question again.\n")
            continue

        query, inherited_slots = context.complete_query(query, standalone_question)
        if inherited_slots:
            print("Completed missing query details from the previous question.")
            print()

        print_detected_information(query)
        print()
        result = run_query(query)
        if result is None:
            print()
            continue

        context.update(query, result)
        answer = generate_natural_response(standalone_question, query, result)
        print()
        print("Answer:")
        print()
        print(answer)
        print()
        question_number += 1


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()
