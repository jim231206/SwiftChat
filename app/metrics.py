from pathlib import Path
import json
import re

import pandas as pd
import ollama

# ============================================================
# FILTER SONGS
# ============================================================

def filter_songs(
    data,
    album=None,
    start_year=None,
    end_year=None,
    single_year=None,
    after_year=None,
    before_year=None
):

    songs = data.copy()

    if album is not None:

        songs = songs[
            songs["album_name"]
            .fillna("")
            .str.lower()
            == album.lower()
        ]

    songs["track_release"] = pd.to_datetime(
        songs["track_release"],
        errors="coerce"
    )

    years = songs["track_release"].dt.year

    if single_year is not None:
        songs = songs[years == single_year]
        years = songs["track_release"].dt.year

    if start_year is not None:
        songs = songs[years >= start_year]
        years = songs["track_release"].dt.year

    if end_year is not None:
        songs = songs[years <= end_year]
        years = songs["track_release"].dt.year

    if after_year is not None:
        songs = songs[years > after_year]
        years = songs["track_release"].dt.year

    if before_year is not None:
        songs = songs[years < before_year]

    return songs


# ============================================================
# FIT
# ============================================================

def top_metric_songs(
    songs,
    metric,
    direction="max",
    number=10
):

    songs = songs.dropna(
        subset=[metric]
    ).copy()

    ascending = direction == "min"

    result = songs.sort_values(
        metric,
        ascending=ascending
    )

    return result[
        [
            "track_name",
            "album_name",
            "track_release",
            metric
        ]
    ].head(number)


def top_metric_albums(songs, metric, order="max", number=10):
    """Rank albums with at least five tracks by an average audio metric."""
    albums = songs.dropna(subset=[metric]).copy()
    track_counts = albums.groupby("album_name")["track_name"].count()
    eligible_albums = track_counts[track_counts >= 5].index
    return (
        albums[albums["album_name"].isin(eligible_albums)]
        .groupby("album_name", as_index=False)[metric]
        .mean()
        .sort_values(metric, ascending=order == "min")
        .head(number)
    )


def metric_trend(songs, metric, group_by="album"):
    """Return chronological average metric values by eligible album or year."""
    data = songs.dropna(subset=[metric]).copy()
    if group_by == "year":
        data["year"] = pd.to_datetime(data["track_release"], errors="coerce").dt.year
        return (
            data.dropna(subset=["year"])
            .groupby("year", as_index=False)[metric]
            .mean()
            .sort_values("year")
            .reset_index(drop=True)
        )

    data["album_release"] = pd.to_datetime(data["album_release"], errors="coerce")
    track_counts = data.groupby("album_name")["track_name"].count()
    eligible = track_counts[track_counts >= 5].index
    data = data[data["album_name"].isin(eligible)]
    result = (
        data.groupby("album_name", as_index=False)
        .agg(album_release=("album_release", "min"), **{metric: (metric, "mean")})
        .dropna(subset=["album_release"])
        .sort_values(["album_release", "album_name"])
        .reset_index(drop=True)
    )
    result.insert(1, "release_year", result["album_release"].dt.year)
    return result.drop(columns=["album_release"])


# ============================================================
# ALBUM STATISTICS
# ============================================================

def calculate_album_stats(album_data):

    return {

        "songs":
            len(album_data),

        "featuring":
            album_data[
                "featuring"
            ].notna().sum(),

        "valence":
            album_data[
                "valence"
            ].mean(),

        "energy":
            album_data[
                "energy"
            ].mean(),

        "loudness":
            album_data[
                "loudness"
            ].mean(),

        "danceability":
            album_data[
                "danceability"
            ].mean(),

        "acousticness":
            album_data[
                "acousticness"
            ].mean(),

        "tempo":
            album_data[
                "tempo"
            ].mean(),

        "duration_ms":
            album_data[
                "duration_ms"
            ].mean(),

        "album_release":
            pd.to_datetime(
                album_data[
                    "album_release"
                ],
                errors="coerce"
            ).iloc[0]
    }


# ============================================================
# COMPARE ALBUMS
# ============================================================

def compare_albums(
    data,
    album1,
    album2
):

    album1_data = data[
        data["album_name"].fillna("").str.lower()
        == album1.lower()
    ].copy()

    album2_data = data[
        data["album_name"].fillna("").str.lower()
        == album2.lower()
    ].copy()

    if (
        album1_data.empty
        or album2_data.empty
    ):
        return None

    return {

        album1:
            calculate_album_stats(
                album1_data
            ),

        album2:
            calculate_album_stats(
                album2_data
            )
    }


# ============================================================
# COMPARE SONGS
# ============================================================

def compare_songs(
    data,
    song1,
    song2
):

    data = data.copy()

    data["track_name_clean"] = (
        data["track_name"]
        .fillna("")
        .str.lower()
        .str.strip()
    )

    song1_data = data[
        data["track_name_clean"]
        == song1.lower().strip()
    ]

    song2_data = data[
        data["track_name_clean"]
        == song2.lower().strip()
    ]

    if (
        song1_data.empty
        or song2_data.empty
    ):
        return None

    def stats(song):

        row = song.iloc[0]

        return {

            "valence":
                row["valence"],

            "energy":
                row["energy"],

            "loudness":
                row["loudness"],

            "danceability":
                row["danceability"],

            "acousticness":
                row["acousticness"],

            "tempo":
                row["tempo"],

            "duration_ms":
                row["duration_ms"],

            "track_release":
                pd.to_datetime(
                    row["track_release"],
                    errors="coerce"
                )
        }

    return {

        song1_data.iloc[0]["track_name"]:
            stats(song1_data),

        song2_data.iloc[0]["track_name"]:
            stats(song2_data)
    }


# ============================================================
# GENERIC COMPARISON
# ============================================================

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


def execute_comparison(
    comparison,
    property_name,
    relation="none"
):

    if comparison is None:

        print(
            "Could not find both items."
        )

        return

    if property_name in COMPARISON_PROPERTIES:

        field, label = (
            COMPARISON_PROPERTIES[
                property_name
            ]
        )

    elif property_name in SONG_COMPARISON_PROPERTIES:

        field, label = (
            SONG_COMPARISON_PROPERTIES[
                property_name
            ]
        )

    else:

        print(
            "I could not identify "
            "what should be compared."
        )

        return

    items = list(
        comparison.keys()
    )

    first = items[0]
    second = items[1]

    value1 = comparison[
        first
    ][field]

    value2 = comparison[
        second
    ][field]

    if relation == "greater_than":

        result = value1 > value2

    elif relation == "less_than":

        result = value1 < value2

    elif relation == "equal":

        result = value1 == value2

    else:

        result = None

    if result is not None:

        if result:

            print(
                f"Yes. {first} satisfies "
                f"the requested comparison: "
                f"{value1} vs {value2}."
            )

        else:

            print(
                f"No. {first} does not satisfy "
                f"the requested comparison: "
                f"{value1} vs {value2}."
            )

        return

    if value1 > value2:

        print(
            f"{first} has higher {label}: "
            f"{value1} vs {value2}."
        )

    elif value2 > value1:

        print(
            f"{second} has higher {label}: "
            f"{value2} vs {value1}."
        )

    else:

        print(
            f"Both have the same {label}: "
            f"{value1}."
        )


# ============================================================
# FIND SIMILAR
# ============================================================

def find_similar_songs(
    data,
    target_song,
    metrics,
    number=5,
    target_data=None
):

    # data = filtered candidate songs
    # target_data = full dataset, so the target song
    # does not have to belong to the filtered candidates

    candidates = data.copy()

    if target_data is None:
        target_data = data

    target_data = target_data.copy()

    target_data["track_name_clean"] = (
        target_data["track_name"]
        .fillna("")
        .str.lower()
        .str.strip()
    )

    candidates["track_name_clean"] = (
        candidates["track_name"]
        .fillna("")
        .str.lower()
        .str.strip()
    )

    # ========================================================
    # FIND TARGET IN FULL DATASET
    # ========================================================

    target = target_data[
        target_data["track_name_clean"]
        == target_song.lower().strip()
    ]

    if target.empty:
        return None

    target_row = target.iloc[0]

    # ========================================================
    # REMOVE TARGET FROM CANDIDATES
    # ========================================================

    candidates = candidates[
        candidates["track_name_clean"]
        != target_song.lower().strip()
    ].copy()

    candidates = candidates.dropna(
        subset=metrics
    )

    if candidates.empty:
        return candidates

    # ========================================================
    # NORMALIZE METRICS
    # ========================================================

    normalized = pd.DataFrame(
        index=candidates.index
    )

    target_normalized = {}

    for metric in metrics:

        minimum = candidates[metric].min()
        maximum = candidates[metric].max()

        if maximum == minimum:

            normalized[metric] = 0.0
            target_normalized[metric] = 0.0

        else:

            normalized[metric] = (
                candidates[metric] - minimum
            ) / (
                maximum - minimum
            )

            target_normalized[metric] = (
                target_row[metric] - minimum
            ) / (
                maximum - minimum
            )

    # ========================================================
    # EUCLIDEAN DISTANCE
    # ========================================================

    distance = 0.0

    for metric in metrics:

        distance += (
            normalized[metric]
            - target_normalized[metric]
        ) ** 2

    candidates["similarity_distance"] = (
        distance ** 0.5
    )

    return candidates.sort_values(
        "similarity_distance"
    )[
        [
            "track_name",
            "album_name",
            *metrics,
            "similarity_distance"
        ]
    ].head(number)
