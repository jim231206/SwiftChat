# Taylor Swift Data Analyst

"Can I ask you a Question...?"

A small, local Python portfolio project for exploring Taylor Swift song and album data with natural-language questions. It supports rankings, comparisons, similarity searches, trends, album/year filters, and follow-up questions. The desktop interface uses PySide6; the same query engine is available in the terminal.

For example, try `Which is the saddest album?`, `Find songs similar to Style`, or `How has energy changed over time?`

## Requirements

- Python 3.10 or newer with `pip`
- [Ollama](https://ollama.com/)
- The local `llama3.2` model for AI-generated answers

## Installation

From the project folder, create a virtual environment and install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` and use `python` instead of `python3` in the commands below.

Download the local language model once:

```bash
ollama pull llama3.2
```

Make sure Ollama is running before using GenAI mode or the desktop interface.

## Run the desktop interface

```bash
python3 app/ui.py
```

## Run the terminal interface

```bash
python3 app/main.py
```

The same query engine and dataset are used by both interfaces.

In the terminal, choose **1** for GenAI questions or **2** for the regression tests. The interface needs Ollama for generated natural-language answers; supported queries have a deterministic parsing fallback if the model is temporarily unavailable.

## Tests

Run every regression suite from the project folder:

```bash
python3 tests/run_tests.py
```

The tests do not need an Ollama server. Terminal mode **2** runs the same suites.

## Project layout

- `app/` — query validation, analysis, conversation context, answer generation, and desktop UI
- `data/taylor_songs.csv` — the dataset used by both interfaces
- `tests/` — parser, response, conversation, trend, and UI regression tests

## Dataset and distribution

The dataset in `data/taylor_songs.csv` is based on the [`taylor` R package by W. Jake Thompson and contributors](https://taylor.wjakethompson.com/articles/taylor), specifically its `taylor_all_songs` song data. The package documents the audio features as originating from SoundStat; this CSV does not include the package's lyrics column.
The database contains songs from Taylor's 12th Studio Album "The Life of a Showgirl" (Standard Edition), as well as every other Taylor swift song prior to the release of aforementioned album.

The upstream [`taylor` repository](https://github.com/wjakethompson/taylor) is published under an [MIT license](https://github.com/wjakethompson/taylor/blob/main/LICENSE.md). Its copyright and full license notice are included in [THIRD_PARTY_LICENSES/taylor-LICENSE.md](THIRD_PARTY_LICENSES/taylor-LICENSE.md). This is the upstream project's license, not a license for SwiftChat's own code. Check any separate conditions attached to the underlying data sources before publishing the CSV.
