from pathlib import Path
import pandas as pd

from analysis import (
    get_valid_albums,
    get_most_energetic_album,
    get_valence_by_album,
    get_top_danceable_songs,
    get_average_duration_by_album,
    get_average_tempo_by_album,
    compare_albums,
    get_top_energy_songs_by_album,
    get_top_danceable_songs_by_album,
    get_average_energy_by_album,
    sort_albums_chronologically,
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

project_dir = Path(__file__).resolve().parent.parent
data_file = project_dir / "data" / "taylor_songs.csv"

df = pd.read_csv(data_file)

print(df.columns.tolist())
print(df.head().to_string())

print("========================================")
print("TAYLOR SWIFT DATA ANALYSIS")
print("========================================")


# --------------------------------------------------
# DATASET
# --------------------------------------------------

print("\nDataset shape:")
print(df.shape)


# --------------------------------------------------
# VALID ALBUMS
# --------------------------------------------------

print("\n========================================")
print("VALID ALBUMS - CHRONOLOGICAL ORDER")
print("========================================")

valid_albums = get_valid_albums(df)

album_dates = (
    df[df["album_name"].isin(valid_albums)]
    [["album_name", "album_release"]]
    .drop_duplicates("album_name")
)

album_dates["album_release"] = pd.to_datetime(
    album_dates["album_release"]
)

album_dates = album_dates.sort_values("album_release")

print(
    album_dates.to_string(index=False)
)


# --------------------------------------------------
# MOST ENERGETIC ALBUM
# --------------------------------------------------

print("\n========================================")
print("MOST ENERGETIC ALBUM")
print("========================================")

print(
    get_most_energetic_album(df)
    .to_string()
)


# --------------------------------------------------
# AVERAGE ENERGY - CHRONOLOGICAL
# --------------------------------------------------

print("\n========================================")
print("AVERAGE ENERGY BY ALBUM - CHRONOLOGICAL")
print("========================================")

energy = get_average_energy_by_album(df)

energy = sort_albums_chronologically(
    df,
    energy
)

print(
    energy.to_string(index=False)
)


# --------------------------------------------------
# VALENCE - CHRONOLOGICAL
# --------------------------------------------------

print("\n========================================")
print("VALENCE BY ALBUM - CHRONOLOGICAL")
print("========================================")

valence = get_valence_by_album(df)

valence = sort_albums_chronologically(
    df,
    valence
)

print(
    valence.to_string(index=False)
)


# --------------------------------------------------
# TOP 10 DANCEABLE SONGS
# --------------------------------------------------

print("\n========================================")
print("TOP 10 MOST DANCEABLE SONGS")
print("========================================")

print(
    get_top_danceable_songs(df)
    .to_string(index=False)
)


# --------------------------------------------------
# AVERAGE DURATION - CHRONOLOGICAL
# --------------------------------------------------

print("\n========================================")
print("AVERAGE SONG DURATION BY ALBUM - CHRONOLOGICAL")
print("========================================")

duration = get_average_duration_by_album(df)

duration = sort_albums_chronologically(
    df,
    duration
)

print(
    duration.to_string(index=False)
)


# --------------------------------------------------
# AVERAGE TEMPO - CHRONOLOGICAL
# --------------------------------------------------

print("\n========================================")
print("AVERAGE TEMPO BY ALBUM - CHRONOLOGICAL")
print("========================================")

tempo = get_average_tempo_by_album(df)

tempo = sort_albums_chronologically(
    df,
    tempo
)

print(
    tempo.to_string(index=False)
)


# --------------------------------------------------
# COMPARE ALBUMS
# --------------------------------------------------

print("\n========================================")
print("ALBUM COMPARISON")
print("========================================")

print("folklore vs evermore:")

print(
    compare_albums(
        df,
        "folklore",
        "evermore"
    )
    .to_string()
)


# --------------------------------------------------
# TOP ENERGY SONGS FROM ALBUM
# --------------------------------------------------

print("\n========================================")
print("TOP ENERGY SONGS FROM 1989")
print("========================================")

print(
    get_top_energy_songs_by_album(
        df,
        "1989"
    )
    .to_string(index=False)
)


# --------------------------------------------------
# TOP DANCEABLE SONGS FROM ALBUM
# --------------------------------------------------

print("\n========================================")
print("TOP DANCEABLE SONGS FROM evermore")
print("========================================")

print(
    get_top_danceable_songs_by_album(
        df,
        "evermore"
    )
    .to_string(index=False)
)


print("\n========================================")
print("ANALYSIS COMPLETE")
print("========================================")