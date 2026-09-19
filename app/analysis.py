import pandas as pd


def sort_albums_chronologically(df, result):
    """
    Sorts album analysis results by the album release date.
    """

    release_dates = (
        df[df["ep"] == False]
        [["album_name", "album_release"]]
        .drop_duplicates("album_name")
    )

    result = result.merge(
        release_dates,
        on="album_name",
        how="left"
    )

    result["album_release"] = pd.to_datetime(
        result["album_release"]
    )

    result = result.sort_values(
        "album_release"
    )

    return result


def get_valid_albums(df):
    """
    Returns albums that:
    - are not marked as EPs
    - contain more than 5 songs
    """

    album_data = df[df["ep"] == False]

    album_counts = album_data.groupby("album_name").size()

    return album_counts[
        album_counts > 5
    ].index.tolist()


def get_valid_album_data(df):
    """
    Returns only songs that belong to valid albums.
    """

    valid_albums = get_valid_albums(df)

    return df[
        (df["ep"] == False)
        & (df["album_name"].isin(valid_albums))
    ]


# --------------------------------------------------
# 1. MOST ENERGETIC ALBUM
# --------------------------------------------------

def get_most_energetic_album(df):

    valid_df = get_valid_album_data(df)

    result = (
        valid_df
        .groupby("album_name")["energy"]
        .mean()
        .sort_values(ascending=False)
    )

    return result.head(1)


# --------------------------------------------------
# 2. VALENCE BY ALBUM
# --------------------------------------------------

def get_valence_by_album(df):

    valid_df = get_valid_album_data(df)

    return (
        valid_df
        .groupby(
            "album_name",
            as_index=False
        )["valence"]
        .mean()
        .sort_values(
            "valence",
            ascending=False
        )
    )


# --------------------------------------------------
# 3. TOP DANCEABLE SONGS
# --------------------------------------------------

def get_top_danceable_songs(df, n=10):

    return (
        df[
            [
                "track_name",
                "album_name",
                "danceability"
            ]
        ]
        .sort_values(
            "danceability",
            ascending=False
        )
        .head(n)
    )


# --------------------------------------------------
# 4. AVERAGE SONG DURATION BY ALBUM
# --------------------------------------------------

def get_average_duration_by_album(df):

    valid_df = get_valid_album_data(df)

    result = (
        valid_df
        .groupby(
            "album_name",
            as_index=False
        )["duration_ms"]
        .mean()
        .sort_values(
            "duration_ms",
            ascending=False
        )
    )

    result["duration_minutes"] = (
        result["duration_ms"] / 60000
    )

    return result


# --------------------------------------------------
# 5. AVERAGE TEMPO BY ALBUM
# --------------------------------------------------

def get_average_tempo_by_album(df):

    valid_df = get_valid_album_data(df)

    return (
        valid_df
        .groupby(
            "album_name",
            as_index=False
        )["tempo"]
        .mean()
        .sort_values(
            "tempo",
            ascending=False
        )
    )


# --------------------------------------------------
# 6. COMPARE TWO ALBUMS
# --------------------------------------------------

def compare_albums(df, album1, album2):
    """
    Compares two valid albums using several statistics.

    Returns:
    - number of songs
    - number of featuring tracks
    - average valence
    - average energy
    - average danceability
    - average acousticness
    - average tempo
    - average duration
    """

    valid_df = get_valid_album_data(df)

    comparison = valid_df[
        valid_df["album_name"].isin(
            [album1, album2]
        )
    ].copy()

    if comparison.empty:
        return pd.DataFrame()

    result = (
        comparison
        .groupby("album_name")
        .agg(
            song_count=(
                "track_name",
                "count"
            ),

            featuring_count=(
                "featuring",
                lambda x: x.notna().sum()
            ),

            average_valence=(
                "valence",
                "mean"
            ),

            average_energy=(
                "energy",
                "mean"
            ),

            average_danceability=(
                "danceability",
                "mean"
            ),

            average_acousticness=(
                "acousticness",
                "mean"
            ),

            average_tempo=(
                "tempo",
                "mean"
            ),

            average_duration_ms=(
                "duration_ms",
                "mean"
            )
        )
        .reset_index()
    )

    result["average_duration_minutes"] = (
        result["average_duration_ms"] / 60000
    )

    result = result.set_index(
        "album_name"
    )

    return result.loc[
        [
            album
            for album in [album1, album2]
            if album in result.index
        ]
    ]


# --------------------------------------------------
# 7. MOST ENERGETIC SONGS FROM AN ALBUM
# --------------------------------------------------

def get_top_energy_songs_by_album(
    df,
    album_name,
    n=10
):

    valid_df = get_valid_album_data(df)

    album = valid_df[
        valid_df["album_name"] == album_name
    ]

    return (
        album[
            [
                "track_name",
                "album_name",
                "energy"
            ]
        ]
        .sort_values(
            "energy",
            ascending=False
        )
        .head(n)
    )


# --------------------------------------------------
# 8. MOST DANCEABLE SONGS FROM AN ALBUM
# --------------------------------------------------

def get_top_danceable_songs_by_album(
    df,
    album_name,
    n=10
):

    valid_df = get_valid_album_data(df)

    album = valid_df[
        valid_df["album_name"] == album_name
    ]

    return (
        album[
            [
                "track_name",
                "album_name",
                "danceability"
            ]
        ]
        .sort_values(
            "danceability",
            ascending=False
        )
        .head(n)
    )


# --------------------------------------------------
# 9. AVERAGE ENERGY BY ALBUM
# --------------------------------------------------

def get_average_energy_by_album(df):

    valid_df = get_valid_album_data(df)

    return (
        valid_df
        .groupby(
            "album_name",
            as_index=False
        )["energy"]
        .mean()
        .sort_values(
            "energy",
            ascending=False
        )
    )


# --------------------------------------------------
# 10. ALBUMS WITH MORE THAN 5 SONGS
# --------------------------------------------------

def get_albums_with_more_than_5_songs(df):

    return get_valid_albums(df)