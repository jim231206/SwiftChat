from pathlib import Path
import json
import re

import pandas as pd
import ollama

# ============================================================
# NORMALIZE QUESTION
# ============================================================

def normalize_question(question):

    question = question.lower().strip()
    question = question.replace("’", "'")

    question = re.sub(
        r"[?!.,;:]+",
        " ",
        question
    )

    question = re.sub(
        r"\s+",
        " ",
        question
    )

    return question

# ============================================================
# YEAR FUNCTIONS
# ============================================================

def find_year_range(question):

    question = normalize_question(question)

    patterns = [

        r"between\s+(20\d{2})\s+and\s+(20\d{2})",

        r"from\s+(20\d{2})\s+to\s+(20\d{2})",

        r"between\s+(20\d{2})\s*[-–]\s*(20\d{2})",
    ]

    for pattern in patterns:

        match = re.search(pattern, question)

        if match:

            year1 = int(match.group(1))
            year2 = int(match.group(2))

            return (
                min(year1, year2),
                max(year1, year2)
            )

    return None, None


def find_single_year(question):

    question = normalize_question(question)

    patterns = [

        r"\bin\s+(20\d{2})\b",
        r"\b(20\d{2})\s+song\b",
        r"\b(20\d{2})\s+songs\b",
        r"\b(20\d{2})\s+track\b",
        r"\b(20\d{2})\s+tracks\b",
    ]

    for pattern in patterns:

        match = re.search(pattern, question)

        if match:
            return int(match.group(1))

    return None


def find_after_year(question):

    question = normalize_question(question)

    match = re.search(
        r"(?:after|since)\s+(20\d{2})",
        question
    )

    if match:
        return int(match.group(1))

    return None


def find_before_year(question):

    question = normalize_question(question)

    match = re.search(
        r"(?:before|until)\s+(20\d{2})",
        question
    )

    if match:
        return int(match.group(1))

    return None

# ============================================================
# ALBUM RESOLUTION
# ============================================================

def resolve_album_name(name, available_albums):

    if name is None:
        return None

    name = str(name).strip()

    for album in available_albums:
        if str(album).strip().lower() == name.lower():
            return album

    normalized = re.sub(
        r"\s*\(taylor['’]?s version\)\s*",
        "",
        name,
        flags=re.IGNORECASE
    ).strip().lower()

    tv_candidates = []

    for album in available_albums:

        album_text = str(album).strip()

        album_normalized = re.sub(
            r"\s*\(taylor['’]?s version\)\s*",
            "",
            album_text,
            flags=re.IGNORECASE
        ).strip().lower()

        if (
            album_normalized == normalized
            and "taylor" in album_text.lower()
        ):
            tv_candidates.append(album)

    if len(tv_candidates) == 1:
        return tv_candidates[0]

    for album in available_albums:

        album_text = str(album).strip()

        album_normalized = re.sub(
            r"\s*\(taylor['’]?s version\)\s*",
            "",
            album_text,
            flags=re.IGNORECASE
        ).strip().lower()

        if album_normalized == normalized:
            return album

    return None

# ============================================================
# CLEAN JSON
# ============================================================

def clean_json_response(text):

    text = text.strip()

    if text.startswith("```"):

        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text
        )

        text = re.sub(
            r"\s*```$",
            "",
            text
        )

    return text.strip()
