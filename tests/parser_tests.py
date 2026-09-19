"""Deterministic regression tests for the query contract.

These tests deliberately use both sensible and hallucinated LLM responses.
They test the validator, so they never require Ollama to be running.
"""

from genaiparser import validate_genai_query

TEST_CASES = [
    {
        "name": "Saddest album ranks albums, not songs",
        "question": "Which is the saddest album?",
        "raw": {"operation": "compare", "target_type": "song", "metric": ["valence"], "direction": "min", "filters": {"start_year": 2020, "end_year": 2022}},
        "expected": {"operation": "fit", "target_type": "album", "metrics": ["valence"], "order": "min", "number": 1, "filters.album": None},
    },
    {
        "name": "Least danceable album ignores a made-up album filter",
        "question": "which album is the least danceable",
        "raw": {"operation": "find_similar", "target_type": "song", "metrics": ["danceability"], "filters": {"album": "1989"}},
        "expected": {"operation": "fit", "target_type": "album", "metrics": ["danceability"], "order": "min", "number": 1, "filters.album": None},
    },
    {
        "name": "Similarity uses album as a candidate filter",
        "question": "Find 3 songs similar to Illicit Affairs from 1989 based on energy and sadness",
        "raw": {"operation": "fit", "target_type": "song", "target": "Illicit Affairs", "metrics": ["energy", "valence"], "order": "min", "number": 3},
        "expected": {"operation": "find_similar", "target_type": "song", "target": "illicit affairs", "metrics": ["energy", "valence"], "order": None, "number": 3, "filters.album": "1989"},
    },
    {
        "name": "Year range is extracted from the question",
        "question": "Find the most energetic songs from 2019 to 2021",
        "raw": {"operation": "fit", "target_type": "song", "metrics": ["energy"], "order": "max"},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["energy"], "order": "max", "filters.start_year": 2019, "filters.end_year": 2021},
    },
    {
        "name": "No similarity keyword means no similarity operation",
        "question": "What are the five happiest songs?",
        "raw": {"operation": "find_similar", "target_type": "song", "metrics": ["valence"], "number": 2},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["valence"], "order": "max", "number": 5},
    },
    {
        "name": "Two named albums with sadder are compared directly",
        "question": "Which album is sadder, evermore or Midnights?",
        "raw": {"operation": "fit", "target_type": "album", "metrics": ["valence"], "order": "min", "filters": {"album": "Midnights"}},
        "expected": {"operation": "compare", "target_type": "album", "target1": "evermore", "target2": "Midnights", "property": "average_valence", "relation": "less_than", "filters.album": None},
    },
    {
        "name": "Between two named albums is a direct comparison",
        "question": "Which album between evermore and 1989 is the saddest?",
        "raw": {"operation": "fit", "target_type": "album", "metrics": ["valence"], "order": "min", "filters": {"album": "evermore"}},
        "expected": {"operation": "compare", "target_type": "album", "target1": "evermore", "target2": "1989", "property": "average_valence", "relation": "less_than", "filters.album": None},
    },
]

# Broader coverage: each case exercises a general parser constraint, not a
# one-off wording patch.
TEST_CASES.extend([
    {
        "name": "Happiest album uses maximum valence",
        "question": "Which is the happiest album?",
        "raw": {"operation": "fit", "target_type": "album", "metrics": ["valence"], "order": "max"},
        "expected": {"operation": "fit", "target_type": "album", "metrics": ["valence"], "order": "max", "number": 1},
    },
    {
        "name": "Album filter is retained when explicitly named",
        "question": "Show me 5 most energetic songs from folklore",
        "raw": {"operation": "fit", "target_type": "song", "metrics": ["energy"], "order": "max", "number": 5, "filters": {"album": "folklore"}},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["energy"], "order": "max", "number": 5, "filters.album": "folklore"},
    },
    {
        "name": "Longest song uses duration maximum",
        "question": "Which song is the longest?",
        "raw": {"operation": "fit", "target_type": "song"},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["duration_ms"], "order": "max", "number": 1},
    },
    {
        "name": "Shortest song uses duration minimum",
        "question": "Which song is the shortest?",
        "raw": {"operation": "fit", "target_type": "song"},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["duration_ms"], "order": "min", "number": 1},
    },
    {
        "name": "Fastest albums use maximum tempo",
        "question": "Show 3 fastest albums",
        "raw": {"operation": "fit", "target_type": "album", "number": 3},
        "expected": {"operation": "fit", "target_type": "album", "metrics": ["tempo"], "order": "max", "number": 3},
    },
    {
        "name": "Slowest album uses minimum tempo",
        "question": "Which album is the slowest?",
        "raw": {"operation": "fit", "target_type": "album"},
        "expected": {"operation": "fit", "target_type": "album", "metrics": ["tempo"], "order": "min", "number": 1},
    },
    {
        "name": "Acoustic ranking keeps a real album filter",
        "question": "What are 4 most acoustic songs from folklore?",
        "raw": {"operation": "fit", "target_type": "song", "metrics": ["acousticness"], "order": "max", "number": 4, "filters": {"album": "folklore"}},
        "expected": {"operation": "fit", "metrics": ["acousticness"], "order": "max", "number": 4, "filters.album": "folklore"},
    },
    {
        "name": "Instrumental ranking verifies after-year filter",
        "question": "Find 4 most instrumental songs after 2015",
        "raw": {"operation": "fit", "target_type": "song", "metrics": ["instrumentalness"], "order": "max", "number": 4, "filters": {"after_year": 2015}},
        "expected": {"operation": "fit", "metrics": ["instrumentalness"], "order": "max", "filters.after_year": 2015},
    },
    {
        "name": "Single-year filter is preserved only from the question",
        "question": "Find 2 happiest songs in 2020",
        "raw": {"operation": "fit", "target_type": "song", "number": 2, "filters": {"single_year": 2020}},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "number": 2, "filters.single_year": 2020},
    },
    {
        "name": "Album ranking supports a verified year range",
        "question": "Show the most energetic albums from 2019 to 2021",
        "raw": {"operation": "fit", "target_type": "album", "metrics": ["energy"], "order": "max", "filters": {"start_year": 2019, "end_year": 2021}},
        "expected": {"operation": "fit", "target_type": "album", "filters.start_year": 2019, "filters.end_year": 2021},
    },
    {
        "name": "Plain album comparison needs no metric",
        "question": "Compare folklore and evermore",
        "raw": {"operation": "compare", "target_type": "album", "target1": "folklore", "target2": "evermore"},
        "expected": {"operation": "compare", "target_type": "album", "target1": "folklore", "target2": "evermore", "property": None, "filters.album": None},
    },
    {
        "name": "Two songs become a song comparison",
        "question": "Which song has more energy, Delicate or Style?",
        "raw": {"operation": "compare", "target_type": "song", "metrics": ["energy"], "property": "energy", "relation": "greater_than"},
        "expected": {"operation": "compare", "target_type": "song", "target1": "Delicate", "target2": "Style", "property": "energy", "relation": "greater_than"},
    },
    {
        "name": "Similarity gets default dimensions when absent",
        "question": "Find songs similar to Delicate",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Delicate"},
        "expected": {"operation": "find_similar", "target_type": "song", "target": "Delicate", "metrics": ["energy", "danceability", "valence", "acousticness"], "order": None},
    },
    {
        "name": "Similarity accepts a verified year candidate filter",
        "question": "Find 2 songs similar to Delicate in 2020",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Delicate", "number": 2, "filters": {"single_year": 2020}},
        "expected": {"operation": "find_similar", "number": 2, "filters.single_year": 2020},
    },
    {
        "name": "Invented year filter is rejected",
        "question": "Find the happiest songs",
        "raw": {"operation": "fit", "target_type": "song", "filters": {"single_year": 2021}},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "filters.single_year": None},
    },
    {
        "name": "Invented album filter is rejected",
        "question": "Find the most energetic songs",
        "raw": {"operation": "fit", "target_type": "song", "filters": {"album": "1989"}},
        "expected": {"operation": "fit", "metrics": ["energy"], "order": "max", "filters.album": None},
    },
    {
        "name": "Two named albums override an incorrect fit operation",
        "question": "Is Red happier than Lover?",
        "raw": {"operation": "fit", "target_type": "album", "metrics": ["valence"], "order": "max"},
        "expected": {"operation": "compare", "target_type": "album", "target1": "Red", "target2": "Lover", "property": "average_valence", "relation": "greater_than"},
    },
    {
        "name": "Taylor's Version album alias resolves canonically",
        "question": "Show the happiest songs from debut",
        "raw": {"operation": "fit", "target_type": "song", "filters": {"album": "debut"}},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "filters.album": "Taylor Swift"},
    },
    {
        "name": "Before-year filter is retained",
        "question": "Show 3 saddest songs before 2019",
        "raw": {"operation": "fit", "target_type": "song", "number": 3, "filters": {"before_year": 2019}},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "min", "filters.before_year": 2019},
    },
    {
        "name": "A nonsensical model operation becomes unknown",
        "question": "Tell me about Taylor Swift",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Delicate"},
        "expected": {"operation": "unknown", "target": None, "target1": None, "target2": None},
    },
    {
        "name": "Album filter is not confused with a similarity target",
        "question": "Find songs similar to Delicate from reputation",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Delicate", "filters": {"album": "reputation"}},
        "expected": {"operation": "find_similar", "target": "Delicate", "filters.album": "reputation"},
    },
    {
        "name": "Requested result count is preserved",
        "question": "Which are the 10 happiest songs?",
        "raw": {"operation": "fit", "target_type": "song", "number": 10},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "number": 10},
    },
    {
        "name": "Duration comparison maps to duration property",
        "question": "Which song is longer, Style or Delicate?",
        "raw": {"operation": "compare", "target_type": "song", "metrics": ["duration_ms"], "order": "max"},
        "expected": {"operation": "compare", "target_type": "song", "target1": "Style", "target2": "Delicate", "property": "duration", "relation": "greater_than"},
    },
    {
        "name": "Malformed metric objects cannot crash the parser",
        "question": "Which song is longer, Delicate or Shake It Off?",
        "raw": {"operation": "compare", "target_type": "song", "metrics": [{"metric": "duration_ms"}]},
        "expected": {"operation": "compare", "target_type": "song", "target1": "Delicate", "target2": "Shake It Off", "metrics": ["duration_ms"], "property": "duration", "relation": "greater_than"},
    },
    {
        "name": "Based-on similarity dimensions override model defaults",
        "question": "Give me songs from reputation that are similar to Shake It Off based on valence.",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Shake It Off", "metrics": ["energy", "danceability", "valence", "acousticness"], "filters": {"album": "reputation"}},
        "expected": {"operation": "find_similar", "target": "Shake It Off", "metrics": ["valence"], "order": None, "filters.album": "reputation"},
    },
])

# General paraphrase and adversarial coverage. These are inputs to the
# validator, never phrases hard-coded into the production parser.
TEST_CASES.extend([
    {"category": "Ranking", "name": "Loudest tracks paraphrase", "question": "Show 4 loudest tracks from Midnights", "raw": {"operation": "compare", "order": "min", "filters": {"album": "Midnights"}}, "expected": {"operation": "fit", "target_type": "song", "metrics": ["loudness"], "order": "max", "number": 4, "filters.album": "Midnights"}},
    {"category": "Ranking", "name": "Quietest tracks on album paraphrase", "question": "Give me two quietest songs on the album Lover", "raw": {"operation": "find_similar", "target": "Lover"}, "expected": {"operation": "fit", "metrics": ["loudness"], "order": "min", "number": 2, "filters.album": "Lover"}},
    {"category": "Ranking", "name": "Least danceable plural ranking", "question": "What are three least danceable songs?", "raw": {"operation": "unknown", "metrics": ["energy"]}, "expected": {"operation": "fit", "metrics": ["danceability"], "order": "min", "number": 3}},
    {"category": "Ranking", "name": "Happy synonym ranking", "question": "Rank 6 happy songs", "raw": {"operation": "fit", "direction": "min"}, "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "number": 6}},
    {"category": "Ranking", "name": "Sad synonym ranking", "question": "Show 7 sad songs", "raw": {"operation": "fit", "direction": "max"}, "expected": {"operation": "fit", "metrics": ["valence"], "order": "min", "number": 7}},
    {"category": "Ranking", "name": "Acoustic ranking defaults to five", "question": "Find acoustic songs", "raw": {"operation": "unknown"}, "expected": {"operation": "fit", "metrics": ["acousticness"], "order": "max", "number": 5}},
    {"category": "Ranking", "name": "Most energetic singular album", "question": "Which album is the most energetic?", "raw": {"operation": "find_similar", "target_type": "song"}, "expected": {"operation": "fit", "target_type": "album", "metrics": ["energy"], "order": "max", "number": 1}},
    {"category": "Ranking", "name": "Longest albums average duration", "question": "Show the 2 longest albums", "raw": {"operation": "fit", "metrics": ["tempo"]}, "expected": {"operation": "fit", "target_type": "album", "metrics": ["duration_ms"], "order": "max", "number": 2}},

    {"category": "Filters", "name": "Released-in year becomes single year", "question": "Show 8 energetic tracks released in 2014", "raw": {"operation": "fit", "filters": {"start_year": 2014, "end_year": 2014}}, "expected": {"operation": "fit", "number": 8, "filters.single_year": 2014, "filters.start_year": None, "filters.end_year": None}},
    {"category": "Filters", "name": "Year range overrides invented single year", "question": "Find happy songs from 2019 to 2021", "raw": {"operation": "fit", "filters": {"single_year": 2020}}, "expected": {"filters.start_year": 2019, "filters.end_year": 2021, "filters.single_year": None}},
    {"category": "Filters", "name": "Before year clears conflicting fields", "question": "Find sad songs before 2020", "raw": {"operation": "fit", "filters": {"start_year": 2020, "before_year": 2020}}, "expected": {"filters.before_year": 2020, "filters.start_year": None, "filters.single_year": None}},
    {"category": "Filters", "name": "After year clears conflicting fields", "question": "Find energetic songs after 2020", "raw": {"operation": "fit", "filters": {"end_year": 2020, "after_year": 2020}}, "expected": {"filters.after_year": 2020, "filters.end_year": None, "filters.single_year": None}},
    {"category": "Filters", "name": "On-album wording creates album filter", "question": "Show the happiest songs on the album Red", "raw": {"operation": "fit", "filters": {}}, "expected": {"filters.album": "Red", "metrics": ["valence"], "order": "max"}},
    {"category": "Filters", "name": "Debut alias after from", "question": "Find acoustic tracks from debut", "raw": {"operation": "fit", "filters": {"album": "Taylor Swift"}}, "expected": {"filters.album": "Taylor Swift", "metrics": ["acousticness"]}},
    {"category": "Filters", "name": "Unmentioned album hallucination removed", "question": "Show the fastest songs", "raw": {"operation": "fit", "filters": {"album": "folklore"}}, "expected": {"filters.album": None, "metrics": ["tempo"], "order": "max"}},

    {"category": "Similarity", "name": "Like wording identifies target", "question": "Recommend tracks like Style", "raw": {"operation": "unknown"}, "expected": {"operation": "find_similar", "target": "Style", "number": 5}},
    {"category": "Similarity", "name": "Closest wording identifies target", "question": "Give me 3 songs closest to Delicate", "raw": {"operation": "fit"}, "expected": {"operation": "find_similar", "target": "Delicate", "number": 3}},
    {"category": "Similarity", "name": "Resembling wording identifies target", "question": "Songs resembling Opalite", "raw": {"operation": "compare"}, "expected": {"operation": "find_similar", "target": "Opalite"}},
    {"category": "Similarity", "name": "Related-to wording identifies target", "question": "Find tracks related to Style", "raw": {"operation": "unknown"}, "expected": {"operation": "find_similar", "target": "Style"}},
    {"category": "Similarity", "name": "Comparable-to wording identifies target", "question": "Find music comparable to Delicate", "raw": {"operation": "fit"}, "expected": {"operation": "find_similar", "target": "Delicate"}},
    {"category": "Similarity", "name": "Explicit loudness similarity dimension", "question": "Find songs like Style based on loudness", "raw": {"operation": "find_similar", "metrics": ["energy"]}, "expected": {"operation": "find_similar", "target": "Style", "metrics": ["loudness"], "order": None}},
    {"category": "Similarity", "name": "Candidate album after target", "question": "Recommend tracks like Style from folklore", "raw": {"operation": "unknown", "filters": {"album": "1989"}}, "expected": {"operation": "find_similar", "target": "Style", "filters.album": "folklore"}},

    {"category": "Comparisons", "name": "Faster song comparison", "question": "Which is faster, Style or Delicate?", "raw": {"operation": "fit"}, "expected": {"operation": "compare", "target_type": "song", "target1": "Style", "target2": "Delicate", "metrics": ["tempo"], "property": "tempo", "relation": "greater_than"}},
    {"category": "Comparisons", "name": "Louder song comparison", "question": "Is Style louder than Delicate?", "raw": {"operation": "unknown", "order": "min"}, "expected": {"operation": "compare", "target_type": "song", "metrics": ["loudness"], "property": "loudness", "relation": "greater_than"}},
    {"category": "Comparisons", "name": "Quieter album comparison", "question": "Which album is quieter, Red or Lover?", "raw": {"operation": "fit"}, "expected": {"operation": "compare", "target_type": "album", "metrics": ["loudness"], "property": "average_loudness", "relation": "less_than"}},
    {"category": "Comparisons", "name": "More energetic album comparison", "question": "Which album is more energetic, folklore or Midnights?", "raw": {"operation": "compare", "direction": "min"}, "expected": {"operation": "compare", "target_type": "album", "metrics": ["energy"], "property": "average_energy", "relation": "greater_than"}},

    {"category": "Ambiguity", "name": "Lover target with separate candidate album", "question": "Find songs like Lover from reputation", "raw": {"operation": "fit", "target_type": "album"}, "expected": {"operation": "find_similar", "target": "Lover", "filters.album": "reputation"}},
    {"category": "Ambiguity", "name": "Red used only as album filter", "question": "Show quiet songs from Red", "raw": {"operation": "find_similar", "target": "Red"}, "expected": {"operation": "fit", "target": None, "filters.album": "Red", "metrics": ["loudness"], "order": "min"}},

    {"category": "Robustness", "name": "String metric is normalized", "question": "Find the happiest songs", "raw": {"operation": "fit", "metric": "valence", "direction": "min"}, "expected": {"operation": "fit", "metrics": ["valence"], "order": "max"}},
    {"category": "Robustness", "name": "Unknown metric is replaced by wording", "question": "Show the loudest songs", "raw": {"operation": "fit", "metrics": ["volume"], "order": "min"}, "expected": {"operation": "fit", "metrics": ["loudness"], "order": "max"}},
    {"category": "Robustness", "name": "LLM result count is ignored without user count", "question": "Show energetic songs", "raw": {"operation": "fit", "number": 1}, "expected": {"operation": "fit", "number": 5, "metrics": ["energy"]}},
    {"category": "Robustness", "name": "Unknown modifier retains explicit partial dimensions", "question": "only based on acousticness?", "raw": {"operation": "unknown", "target_type": "song", "relation": "greater_than"}, "expected": {"operation": "unknown", "metrics": ["acousticness"], "relation": "none"}},
    {"category": "Trend", "name": "Energy evolution across albums", "question": "How has energy changed across albums?", "raw": {"operation": "fit", "target_type": "song", "order": "max"}, "expected": {"operation": "trend", "metrics": ["energy"], "order": None, "group_by": "album"}},
    {"category": "Trend", "name": "Valence evolution over years", "question": "Show the evolution of valence over the years", "raw": {"operation": "unknown", "group_by": "album"}, "expected": {"operation": "trend", "metrics": ["valence"], "group_by": "year"}},
    {"category": "Trend", "name": "Danceability trend over time defaults to albums", "question": "How has danceability changed over time?", "raw": {"operation": "compare", "order": "min"}, "expected": {"operation": "trend", "metrics": ["danceability"], "order": None, "group_by": "album"}},
    {"category": "Trend", "name": "Loudness trend respects year range", "question": "Show the loudness trend from 2015 to 2022", "raw": {"operation": "trend", "metrics": ["energy"], "filters": {"single_year": 2020}}, "expected": {"operation": "trend", "metrics": ["loudness"], "filters.start_year": 2015, "filters.end_year": 2022}},
    {"category": "Trend", "name": "Raw trend grouping accepted without wording cue", "question": "Show the evolution of acousticness", "raw": {"operation": "trend", "metrics": ["acousticness"], "group_by": "year"}, "expected": {"operation": "trend", "metrics": ["acousticness"], "group_by": "year"}},
    {"category": "Trend", "name": "Ranking wording remains fit", "question": "Show the most energetic albums", "raw": {"operation": "trend", "metrics": ["energy"], "group_by": "album"}, "expected": {"operation": "fit", "metrics": ["energy"], "order": "max", "group_by": None}},
    {"category": "Trend", "name": "How-did evolution implies trend without time phrase", "question": "How did valence evolve?", "raw": {"operation": "fit", "target_type": "song", "order": "max"}, "expected": {"operation": "trend", "metrics": ["valence"], "order": None, "group_by": "album"}},
])

TEST_CASES.extend([
    {
        "name": "Danceability comparison uses an album-average property",
        "question": "Which album is more danceable, 1989 or folklore?",
        "raw": {"operation": "compare", "target_type": "album", "metrics": ["danceability"]},
        "expected": {"operation": "compare", "target_type": "album", "target1": "1989", "target2": "folklore", "property": "average_danceability", "relation": "greater_than"},
    },
    {
        "name": "Multiple explicit similarity dimensions are retained",
        "question": "Find songs similar to Delicate based on acousticness and tempo",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Delicate", "metrics": ["energy"]},
        "expected": {"operation": "find_similar", "target": "Delicate", "metrics": ["acousticness", "tempo"], "order": None},
    },
    {
        "name": "TTPD alias is accepted as an album filter",
        "question": "Show the happiest songs from TTPD",
        "raw": {"operation": "fit", "target_type": "song", "filters": {"album": "The Tortured Poets Department"}},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "filters.album": "THE TORTURED POETS DEPARTMENT"},
    },
    {
        "name": "After-year filter rejects a different invented year",
        "question": "Find energetic songs after 2018",
        "raw": {"operation": "fit", "target_type": "song", "filters": {"after_year": 2020}},
        "expected": {"operation": "fit", "metrics": ["energy"], "order": "max", "filters.after_year": 2018},
    },
    {
        "name": "Similarity without a real song target becomes unknown",
        "question": "Find songs similar to my favorite track",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Delicate"},
        "expected": {"operation": "unknown", "target": None, "target1": None, "target2": None},
    },
    {
        "name": "ME punctuation prevents ordinary-word false positives",
        "question": "Find songs similar to ME!",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "ME!"},
        "expected": {"operation": "find_similar", "target": "ME!"},
    },
    {
        "name": "Mixed malformed and valid metric values keep the valid one",
        "question": "Find the most energetic songs",
        "raw": {"operation": "fit", "target_type": "song", "metrics": [{"metric": "valence"}, "energy"]},
        "expected": {"operation": "fit", "metrics": ["energy"], "order": "max"},
    },
    {
        "name": "Requested result count is capped safely",
        "question": "Show 99 happiest songs",
        "raw": {"operation": "fit", "target_type": "song", "number": 99},
        "expected": {"operation": "fit", "metrics": ["valence"], "order": "max", "number": 50},
    },
    {
        "name": "Explicit Taylor's Version overrides overlapping base album",
        "question": "Compare Fearless and Speak Now (Taylor's Version)",
        "raw": {"operation": "compare", "target_type": "album", "relation": "equal"},
        "expected": {"operation": "compare", "target_type": "album", "target1": "Fearless", "target2": "Speak Now (Taylor's Version)", "filters.album": None},
    },
    {
        "name": "Explicit most energetic overrides inverted model direction",
        "question": "What are 5 songs released in 2014 that are the most energetic?",
        "raw": {"operation": "fit", "target_type": "song", "metrics": ["energy"], "order": "min", "number": 5, "filters": {"start_year": 2014, "end_year": 2014}},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["energy"], "order": "max", "number": 5, "filters.single_year": 2014, "filters.start_year": None, "filters.end_year": None},
    },
    {
        "name": "Loudest songs use maximum loudness",
        "question": "which songs are the loudest?",
        "raw": {"operation": "unknown", "target_type": "song", "order": "max"},
        "expected": {"operation": "fit", "target_type": "song", "metrics": ["loudness"], "order": "max", "number": 5},
    },
    {
        "name": "Quietest albums use minimum average loudness",
        "question": "Which are the 3 quietest albums?",
        "raw": {"operation": "fit", "target_type": "album", "metrics": ["loudness"], "order": "max", "number": 3},
        "expected": {"operation": "fit", "target_type": "album", "metrics": ["loudness"], "order": "min", "number": 3},
    },
    {
        "name": "Album and song name collision does not invent similarity",
        "question": "which songs from lover are the quietest?",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "Lover", "metrics": ["loudness"], "filters": {"album": "Lover"}, "number": 5},
        "expected": {"operation": "fit", "target_type": "song", "target": None, "metrics": ["loudness"], "order": "min", "number": 5, "filters.album": "Lover"},
    },
    {
        "name": "Showgirl song target does not become an album filter",
        "question": "Find songs similar to the life of a showgirl",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "The Life Of A Showgirl", "metrics": ["energy", "danceability", "valence", "acousticness"], "filters": {"album": "The Life of a Showgirl"}},
        "expected": {"operation": "find_similar", "target": "The Life Of A Showgirl", "filters.album": None},
    },
    {
        "name": "TTPD song target does not become an album filter",
        "question": "Find songs similar to The Tortured Poets Department",
        "raw": {"operation": "find_similar", "target_type": "song", "target": "The Tortured Poets Department", "filters": {"album": "THE TORTURED POETS DEPARTMENT"}},
        "expected": {"operation": "find_similar", "target": "The Tortured Poets Department", "filters.album": None},
    },
    {
        "name": "Context resolves two album-song name collisions",
        "question": "Show me tracks like Red from evermore",
        "raw": {"operation": "unknown", "target_type": "song", "number": 5},
        "expected": {"operation": "find_similar", "target_type": "song", "target": "Red", "number": 5, "filters.album": "evermore"},
    },
    {
        "name": "Closest-to wording resolves target and candidate album",
        "question": "Give me songs in evermore closest to Red",
        "raw": {"operation": "fit", "target_type": "album", "target": "evermore"},
        "expected": {"operation": "find_similar", "target_type": "song", "target": "Red", "filters.album": "evermore"},
    },
])


def _value_at(query, dotted_key):
    value = query
    for key in dotted_key.split("."):
        value = value[key]
    return value


def run_parser_tests():
    """Run all parser regression cases and return True only when all pass."""
    passed = 0
    category_results = {}

    def category_for(case):
        if case.get("category"):
            return case["category"]
        name = case["name"].casefold()
        operation = case["expected"].get("operation")
        if any(word in name for word in ("malformed", "invented", "nonsensical", "capped", "invalid")):
            return "Robustness"
        if any(word in name for word in ("collision", "overlapping", "target does not")):
            return "Ambiguity"
        if operation == "find_similar" or "similarity" in name:
            return "Similarity"
        if operation == "compare" or "comparison" in name or "two named" in name:
            return "Comparisons"
        if "filter" in name or "year" in name or "alias" in name:
            return "Filters"
        return "Ranking"

    categories = {}
    for case in TEST_CASES:
        categories.setdefault(category_for(case), []).append(case)

    print("\nParser regression tests")
    for category, cases in categories.items():
        category_passed = 0
        print(f"\n[{category}]\n")
        for case in cases:
            query = validate_genai_query(case["raw"], case["question"])
            failures = [
                f"{key}: expected {expected!r}, got {_value_at(query, key)!r}"
                for key, expected in case["expected"].items()
                if _value_at(query, key) != expected
            ]
            if failures:
                print(f"FAIL  {case['name']}")
                for failure in failures:
                    print(f"      {failure}")
            else:
                passed += 1
                category_passed += 1
                print(f"PASS  {case['name']}")
        category_results[category] = (category_passed, len(cases))

    print("\nCategory summary\n")
    for category, (category_passed, category_total) in category_results.items():
        status = "PASS" if category_passed == category_total else "FAIL"
        print(f"{status}  {category}: {category_passed}/{category_total}")
    print(f"\n{passed}/{len(TEST_CASES)} parser tests passed.")
    return passed == len(TEST_CASES)
