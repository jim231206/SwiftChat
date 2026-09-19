import json
import re

import ollama

from config import COMPARISON_PROPERTIES, SONG_COMPARISON_PROPERTIES, album_aliases, df
from extractquery import clean_json_response, find_after_year, find_before_year, find_single_year, find_year_range, normalize_question, resolve_album_name


VALID_METRICS = {"energy", "danceability", "valence", "loudness", "acousticness", "instrumentalness", "tempo", "duration_ms"}
DEFAULT_SIMILARITY_METRICS = ["energy", "danceability", "valence", "acousticness"]
SIMILARITY_ALIASES = {"sadness": "valence", "happiness": "valence"}
METRIC_WORDS = {
    "least danceable": ("danceability", "min"),
    "saddest": ("valence", "min"), "sadder": ("valence", "min"), "sad": ("valence", "min"),
    "happiest": ("valence", "max"), "happier": ("valence", "max"), "happy": ("valence", "max"),
    "energetic": ("energy", "max"), "energy": ("energy", "max"),
    "least loud": ("loudness", "min"), "quietest": ("loudness", "min"), "quieter": ("loudness", "min"), "quiet": ("loudness", "min"),
    "loudest": ("loudness", "max"), "louder": ("loudness", "max"), "loud": ("loudness", "max"),
    "danceable": ("danceability", "max"), "acoustic": ("acousticness", "max"),
    "instrumental": ("instrumentalness", "max"), "fast": ("tempo", "max"),
    "fastest": ("tempo", "max"), "faster": ("tempo", "max"),
    "slow": ("tempo", "min"), "slowest": ("tempo", "min"), "slower": ("tempo", "min"),
    "long": ("duration_ms", "max"), "longest": ("duration_ms", "max"), "longer": ("duration_ms", "max"),
    "short": ("duration_ms", "min"), "shortest": ("duration_ms", "min"), "shorter": ("duration_ms", "min"),
}
COMPARISON_PROPERTIES_BY_METRIC = {
    "album": {"valence": "average_valence", "energy": "average_energy", "danceability": "average_danceability", "loudness": "average_loudness", "acousticness": "average_acousticness", "tempo": "average_tempo", "duration_ms": "average_duration"},
    "song": {"valence": "valence", "energy": "energy", "danceability": "danceability", "loudness": "loudness", "acousticness": "acousticness", "tempo": "tempo", "duration_ms": "duration"},
}
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _empty_filters():
    return {"album": None, "start_year": None, "end_year": None, "single_year": None, "after_year": None, "before_year": None}


def _clean_year(value):
    try:
        value = int(value)
        return value if 1900 <= value <= 2100 else None
    except (TypeError, ValueError):
        return None


def _text(value):
    return normalize_question(str(value or "")).strip()


def _resolve_album(value):
    if value is None:
        return None
    value = album_aliases.get(_text(value), value)
    return resolve_album_name(value, df["album_name"].dropna().unique().tolist())


def _ordered_mentions(question, values, resolver=None):
    text = _text(question)
    matches = []
    for value in values:
        phrase = _text(value)
        if not phrase:
            continue
        match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text)
        if match:
            canonical = resolver(value) if resolver else value
            if canonical:
                matches.append((match.start(), canonical))
    ordered = []
    for _, value in sorted(matches):
        if value not in ordered:
            ordered.append(value)
    return ordered


def _mentioned_albums(question):
    text = _text(question)
    matches = []
    for alias, canonical in album_aliases.items():
        match = re.search(rf"(?<!\w){re.escape(_text(alias))}(?!\w)", text)
        if match and (album := _resolve_album(canonical)):
            matches.append((match.start(), match.end(), album))
    for album in df["album_name"].dropna().unique():
        match = re.search(rf"(?<!\w){re.escape(_text(album))}(?!\w)", text)
        if match:
            matches.append((match.start(), match.end(), album))
    ordered = []
    selected_spans = []
    for start, end, album in sorted(
        matches,
        key=lambda item: (item[0], -(item[1] - item[0])),
    ):
        if any(start >= kept_start and end <= kept_end for kept_start, kept_end in selected_spans):
            continue
        selected_spans.append((start, end))
        if album not in ordered:
            ordered.append(album)
    return ordered


def _candidate_album_filter(question):
    """Return an album only when wording explicitly uses it as a filter."""
    matches = []
    phrases = list(album_aliases) + df["album_name"].dropna().unique().tolist()
    for phrase in sorted(phrases, key=lambda value: len(_text(value)), reverse=True):
        match = re.search(
            rf"\b(?:from|on|in)\s+(?:the\s+album\s+)?{re.escape(_text(phrase))}(?!\w)",
            _text(question),
        )
        if match and (album := _resolve_album(phrase)):
            matches.append((match.start(), -len(_text(phrase)), album))
    return sorted(matches)[0][2] if matches else None


def _mentioned_songs(question):
    text, raw = _text(question), str(question).casefold()
    matches = []
    for title in df["track_name"].dropna().unique():
        phrase = _text(title)
        if len(phrase) < 3:
            match = re.search(rf"(?<!\w){re.escape(str(title).casefold())}(?!\w)", raw)
        else:
            match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text)
        if match:
            matches.append((match.start(), title))
    return [title for _, title in sorted(matches)]


def _similarity_song_target(question):
    """Resolve the first song named after an explicit similarity phrase."""
    match = re.search(
        r"\b(?:similar\s+to|closest\s+to|related\s+to|comparable\s+to|resembling|like)\b(.+)",
        str(question),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    songs = _mentioned_songs(match.group(1))
    return songs[0] if songs else None


def _question_metric(question):
    text = _text(question)
    for phrase, value in sorted(METRIC_WORDS.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            return value
    return None


def _requested_number(question):
    """Extract an explicit result count while ignoring four-digit years."""
    text = _text(question)
    for word, value in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", text):
            return value
    for match in re.finditer(r"\b\d+\b", text):
        value = int(match.group())
        # Four-digit years are filtered out; oversized requested counts are
        # retained here and safely capped when the final query is built.
        if 1 <= value <= 999:
            return value
    return None


def _similarity_metrics_from_question(question):
    """Return only metrics explicitly requested after 'based on'."""
    match = re.search(r"\bbased\s+on\s+(.+)", _text(question))
    if not match:
        return []
    phrase = match.group(1)
    found = []
    direct_matches = []
    for name in VALID_METRICS:
        metric_match = re.search(rf"\b{re.escape(name)}\b", phrase)
        if metric_match:
            direct_matches.append((metric_match.start(), name))
    for _, name in sorted(direct_matches):
        found.append(name)
    for word, (metric, _) in sorted(METRIC_WORDS.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", phrase) and metric not in found:
            found.append(metric)
    for word, metric in SIMILARITY_ALIASES.items():
        if re.search(rf"\b{re.escape(word)}\b", phrase) and metric not in found:
            found.append(metric)
    return found


def _explicit_metrics(question):
    """Find dataset metric names or common aliases anywhere in a question."""
    text = _text(question)
    found = []
    for metric in sorted(VALID_METRICS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(metric)}\b", text):
            found.append(metric)
    for alias, metric in SIMILARITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", text) and metric not in found:
            found.append(metric)
    return found


def _filters(question, raw_filters, allowed_album):
    filters = _empty_filters()
    raw_album = _resolve_album(raw_filters.get("album"))
    # Explicit wording such as "from folklore" or "on the album Red" is
    # sufficient; it must not depend on the LLM repeating the same filter.
    if allowed_album:
        filters["album"] = allowed_album
    years = {int(year) for year in re.findall(r"\b20\d{2}\b", _text(question))}
    for key in filters:
        if key != "album":
            year = _clean_year(raw_filters.get(key))
            filters[key] = year if year in years else None
    start, end = find_year_range(question)
    if start is not None:
        filters.update({"start_year": start, "end_year": end, "single_year": None, "after_year": None, "before_year": None})
    elif (year := find_single_year(question)) is not None:
        filters.update({"start_year": None, "end_year": None, "single_year": year, "after_year": None, "before_year": None})
    elif (year := find_after_year(question)) is not None:
        filters.update({"start_year": None, "end_year": None, "single_year": None, "after_year": year, "before_year": None})
    elif (year := find_before_year(question)) is not None:
        filters.update({"start_year": None, "end_year": None, "single_year": None, "after_year": None, "before_year": year})
    return filters


def _json_object_from_response(content):
    """Accept JSON wrapped in Markdown or a short model explanation."""
    cleaned = clean_json_response(str(content))
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start == -1:
            return None
        try:
            value, _ = json.JSONDecoder().raw_decode(cleaned[start:])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def ask_genai(question):
    prompt = f'''Return only valid JSON for this Taylor Swift dataset question.
Schema: {{"operation":"fit"|"compare"|"find_similar"|"trend", "target_type":"song"|"album", "target":null|string, "target1":null|string, "target2":null|string, "metrics":[], "order":"min"|"max"|null, "group_by":"album"|"year"|null, "property":null|string, "relation":"greater_than"|"less_than"|"equal"|"none", "number":integer, "filters":{{"album":null|string,"start_year":null|integer,"end_year":null|integer,"single_year":null|integer,"after_year":null|integer,"before_year":null|integer}}}}.
Use find_similar only for similarity requests, with a song target and candidate filters. Use compare for two named songs or albums. Use fit for rankings. Use trend for change/evolution over time, grouped by album or year. Never invent titles, albums, or dates. sad means valence/min; happy means valence/max.
Question: {question}'''
    try:
        response = ollama.chat(model="llama3.2", messages=[{"role": "user", "content": prompt}])
        parsed = _json_object_from_response(response["message"]["content"])
    except Exception:
        # Ollama may be unavailable even though the deterministic query
        # layer can still answer the supported dataset questions.
        parsed = None
    if parsed is None:
        # For supported questions, deterministic entity/metric extraction is
        # safer than failing just because the model added non-JSON text.
        parsed = {}
    return validate_genai_query(parsed, question)


def validate_genai_query(query, question=None):
    """Build one trusted query contract from LLM JSON and verified entities."""
    if not isinstance(query, dict):
        return None
    question = question or ""
    text = _text(question)
    raw_filters = query.get("filters") if isinstance(query.get("filters"), dict) else {}
    raw_metrics = query.get("metrics", query.get("metric", []))
    raw_metrics = [raw_metrics] if isinstance(raw_metrics, str) else raw_metrics
    metrics = (
        [value for value in raw_metrics if isinstance(value, str) and value in VALID_METRICS]
        if isinstance(raw_metrics, list)
        else []
    )
    # A modifier-only follow-up may not contain enough information for an
    # operation, but its explicit dimensions are still valid partial slots.
    explicit_similarity_metrics = _similarity_metrics_from_question(question)
    if explicit_similarity_metrics:
        metrics = explicit_similarity_metrics
    metric_hint = _question_metric(question)
    if metric_hint and not re.search(r"\bbased\s+on\b", _text(question)):
        metrics = [metric_hint[0]]
    order = query.get("order", query.get("direction"))
    # Explicit comparative wording in the user's question is authoritative.
    # A plausible but inverted LLM value (for example energetic/min) must not
    # override the deterministic meaning of "most" or "least".
    if metric_hint:
        order = metric_hint[1]
    elif order not in {"min", "max"}:
        order = None

    albums, songs = _mentioned_albums(question), _mentioned_songs(question)
    similarity = bool(re.search(r"\b(similar|like|resembling|comparable|closest|related)\b", text))
    trend = bool(
        re.search(
            r"\b(trend|evolution|evolved|changed?\s+over\s+time|changes?\s+over\s+time|"
            r"across\s+(?:the\s+)?albums|over\s+the\s+years|through\s+the\s+years)\b",
            text,
        )
        or re.search(
            r"\bhow\s+(?:has|have|did)\b.*\b(?:change[sd]?|evolve[sd]?)\b",
            text,
        )
    )
    similarity_target = _similarity_song_target(question) if similarity else None
    raw_operation = query.get("operation")
    target_type = query.get("target_type") if query.get("target_type") in {"song", "album"} else None

    if trend:
        operation, target_type, target, target1, target2 = "trend", "album", None, None, None
        metrics = (_explicit_metrics(question) or metrics)[:1]
        order = None
    elif similarity and similarity_target:
        operation, target_type, target, target1, target2 = "find_similar", "song", similarity_target, None, None
    elif len(albums) == 2 and (raw_operation == "compare" or metric_hint):
        operation, target_type, target, target1, target2 = "compare", "album", None, albums[0], albums[1]
    elif len(songs) == 2 and (raw_operation == "compare" or metric_hint):
        operation, target_type, target, target1, target2 = "compare", "song", None, songs[0], songs[1]
    elif metrics and order in {"min", "max"}:
        operation, target, target1, target2 = "fit", None, None, None
        target_type = "album" if re.search(r"\balbums?\b", text) else "song"
    else:
        operation, target, target1, target2 = "unknown", None, None, None

    candidate_album = _candidate_album_filter(question)
    filters = _filters(question, raw_filters, candidate_album)
    if operation == "find_similar":
        metrics = _similarity_metrics_from_question(question) or metrics or DEFAULT_SIMILARITY_METRICS
        order = None
        if candidate_album:
            filters["album"] = candidate_album
    elif operation == "compare":
        filters["album"] = None

    raw_group_by = query.get("group_by")
    if operation == "trend":
        if re.search(r"\b(?:over|through|by|per)\s+(?:the\s+)?years?\b|\bby\s+year\b", text):
            group_by = "year"
        elif re.search(r"\b(?:across|by|per)\s+(?:the\s+)?albums?\b", text):
            group_by = "album"
        else:
            group_by = raw_group_by if raw_group_by in {"album", "year"} else "album"
    else:
        group_by = None

    properties = set(COMPARISON_PROPERTIES) | set(SONG_COMPARISON_PROPERTIES)
    property_name = query.get("property") if query.get("property") in properties else None
    relation = query.get("relation") if query.get("relation") in {"greater_than", "less_than", "equal", "none"} else "none"
    if operation != "compare":
        property_name = None
        relation = "none"
    elif metrics:
        property_name = COMPARISON_PROPERTIES_BY_METRIC[target_type].get(metrics[0])
        relation = "less_than" if order == "min" else "greater_than"

    requested_number = _requested_number(question)
    if requested_number is not None:
        number = requested_number
    elif operation in {"fit", "compare"} and re.search(r"\b(which|what)\s+(song|album)?\s*is\s+the\b", text):
        number = 1
    else:
        # Result counts must come from the user, not from an LLM guess.
        number = 5
    return {"operation": operation, "target_type": target_type, "target": target, "target1": target1, "target2": target2, "metrics": metrics, "order": order, "group_by": group_by, "property": property_name, "relation": relation, "number": max(1, min(number, 50)), "filters": filters}
