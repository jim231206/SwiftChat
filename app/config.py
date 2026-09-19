from pathlib import Path
import json
import re

import pandas as pd
import ollama


# ============================================================
# LOAD DATA
# ============================================================

project_dir = Path(__file__).resolve().parent.parent
data_file = project_dir / "data" / "taylor_songs.csv"

df = pd.read_csv(data_file)

# ============================================================
# METRICS
# ============================================================

METRICS = {

    "energetic": ("energy", "max"),
    "energy": ("energy", "max"),

    "loud": ("loudness", "max"),
    "louder": ("loudness", "max"),
    "loudest": ("loudness", "max"),
    "least loud": ("loudness", "min"),
    "quieter": ("loudness", "min"),
    "quietest": ("loudness", "min"),

    "most danceable": ("danceability", "max"),
    "danceability": ("danceability", "max"),

    "least danceable": ("danceability", "min"),

    "sad": ("valence", "min"),
    "sadder": ("valence", "min"),
    "saddest": ("valence", "min"),

    "happy": ("valence", "max"),
    "happier": ("valence", "max"),
    "happiest": ("valence", "max"),

    "acoustic": ("acousticness", "max"),
    "acousticness": ("acousticness", "max"),

    "instrumental": ("instrumentalness", "max"),
    "instrumentalness": ("instrumentalness", "max"),

    "fast": ("tempo", "max"),
    "faster": ("tempo", "max"),
    "fastest": ("tempo", "max"),

    "slow": ("tempo", "min"),
    "slower": ("tempo", "min"),
    "slowest": ("tempo", "min"),

    "long": ("duration_ms", "max"),
    "longer": ("duration_ms", "max"),
    "longest": ("duration_ms", "max"),

    "short": ("duration_ms", "min"),
    "shorter": ("duration_ms", "min"),
    "shortest": ("duration_ms", "min"),
}

COMPARISON_PROPERTIES = {

    "number_of_songs":
        ("songs", "number of songs"),

    "featuring_count":
        ("featuring", "featuring artists"),

    "average_valence":
        ("valence", "average valence"),

    "average_energy":
        ("energy", "average energy"),

    "average_loudness":
        ("loudness", "average loudness"),

    "average_danceability":
        ("danceability", "average danceability"),

    "average_acousticness":
        ("acousticness", "average acousticness"),

    "average_tempo":
        ("tempo", "average tempo"),

    "average_duration":
        ("duration_ms", "average duration"),

    "release_date":
        ("album_release", "release date")
}


SONG_COMPARISON_PROPERTIES = {

    "valence":
        ("valence", "valence"),

    "energy":
        ("energy", "energy"),

    "loudness":
        ("loudness", "loudness"),

    "danceability":
        ("danceability", "danceability"),

    "acousticness":
        ("acousticness", "acousticness"),

    "tempo":
        ("tempo", "tempo"),

    "duration":
        ("duration_ms", "duration"),

    "release_date":
        ("track_release", "release date")
}

album_aliases = {

        "debut":
            "Taylor Swift",

        "self titled":
            "Taylor Swift",

        "self-titled":
            "Taylor Swift",

        "taylor swift":
            "Taylor Swift",

        "fearless":
            "Fearless",

        "speak now":
            "Speak Now",

        "red":
            "Red",

        "1989":
            "1989",

        "reputation":
            "reputation",

        "lover":
            "Lover",

        "folklore":
            "folklore",

        "evermore":
            "evermore",

        "midnights":
            "Midnights",

        "ttpd":
            "The Tortured Poets Department",

        "tortured poets":
            "The Tortured Poets Department",

        "the tortured poets":
            "The Tortured Poets Department",

        "tortured poets department":
            "The Tortured Poets Department",

        "the tortured poets department":
            "The Tortured Poets Department",

        "the life of a showgirl":
            "The Life of a Showgirl",

        "life of a showgirl":
            "The Life of a Showgirl"
    }
