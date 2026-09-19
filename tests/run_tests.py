"""Run all project regression suites from any working directory."""

from pathlib import Path
import sys

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "app"))

from tests.parser_tests import run_parser_tests
from tests.response_tests import run_response_tests
from tests.conversation_tests import run_conversation_tests
from tests.trend_tests import run_trend_tests
from tests.ui_tests import run_ui_tests


def main():
    results = [
        run_parser_tests(),
        run_response_tests(),
        run_conversation_tests(),
        run_trend_tests(),
        run_ui_tests(),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
