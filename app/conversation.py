"""Small, deterministic conversation context for safe CLI follow-ups."""

from copy import deepcopy
import re


METRIC_PHRASES = {
    ("valence", "min"): "saddest",
    ("valence", "max"): "happiest",
    ("energy", "min"): "least energetic",
    ("energy", "max"): "most energetic",
    ("danceability", "min"): "least danceable",
    ("danceability", "max"): "most danceable",
    ("loudness", "min"): "quietest",
    ("loudness", "max"): "loudest",
    ("acousticness", "min"): "least acoustic",
    ("acousticness", "max"): "most acoustic",
    ("instrumentalness", "min"): "least instrumental",
    ("instrumentalness", "max"): "most instrumental",
    ("tempo", "min"): "slowest",
    ("tempo", "max"): "fastest",
    ("duration_ms", "min"): "shortest",
    ("duration_ms", "max"): "longest",
}

METRIC_LANGUAGE = re.compile(
    r"\b(sad(?:der|dest)?|happ(?:y|ier|iest)|energetic|energy|danceable|acoustic|instrumental|"
    r"fast|slow|long|short|loud|quiet|valence|tempo|duration)\w*\b",
    re.IGNORECASE,
)


class ConversationContext:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_query = None
        self.focus_album = None
        self.focus_song = None

    def _last_metric_phrase(self):
        if not self.last_query:
            return None
        metrics = self.last_query.get("metrics") or []
        if isinstance(metrics, str):
            metrics = [metrics]
        return METRIC_PHRASES.get((metrics[0], self.last_query.get("order"))) if metrics else None

    @staticmethod
    def _append_album_filter(question, album):
        """Append a candidate-album phrase while preserving final punctuation."""
        match = re.search(r"([?.!])$", question)
        if match:
            return f"{question[:-1].rstrip()} from {album}{match.group(1)}"
        return f"{question.rstrip()} from {album}"

    def resolve(self, question):
        """Return a standalone question and whether context changed it."""
        original = question.strip()
        if not original or not self.last_query:
            return original, False

        resolved = original
        target_type = self.last_query.get("target_type")

        # Compact follow-up: "What about the quietest?"
        match = re.match(r"^(?:and\s+)?what\s+about\s+(.+)$", resolved, re.IGNORECASE)
        if match:
            subject = "album" if target_type == "album" else "songs"
            verb = "is" if subject == "album" else "are"
            resolved = f"Which {subject} {verb} {match.group(1)}"

        if self.focus_album:
            resolved = re.sub(r"\bthat\s+album\b", self.focus_album, resolved, flags=re.IGNORECASE)
            if re.search(r"\b(?:songs?|tracks?)\s+from\s+it\b", resolved, re.IGNORECASE):
                resolved = re.sub(r"\bit\b", self.focus_album, resolved, flags=re.IGNORECASE)
            # Possessive references scope any song/track request to the last
            # real album result, independent of the surrounding wording.
            elif re.search(r"\bits\b", resolved, re.IGNORECASE) and re.search(r"\b(?:songs?|tracks?)\b", resolved, re.IGNORECASE):
                resolved = re.sub(r"\bits\b", "the", resolved, flags=re.IGNORECASE)
                resolved = self._append_album_filter(resolved, self.focus_album)
        if self.focus_song:
            resolved = re.sub(r"\bthat\s+song\b", self.focus_song, resolved, flags=re.IGNORECASE)
            resolved = re.sub(r"\b(?:similar|closest)\s+to\s+it\b", lambda m: m.group(0)[:-2] + self.focus_song, resolved, flags=re.IGNORECASE)

        # "Show me songs from it" inherits only the previous metric/order;
        # all entity and filter extraction still goes through the validator.
        if self.focus_album and re.search(r"\b(?:songs?|tracks?)\b", resolved, re.IGNORECASE) and not METRIC_LANGUAGE.search(resolved):
            phrase = self._last_metric_phrase()
            if phrase:
                resolved = re.sub(r"\b(songs?|tracks?)\b", rf"{phrase} \1", resolved, count=1, flags=re.IGNORECASE)

        return resolved, resolved != original

    def complete_query(self, parsed_query, question):
        """Fill missing slots of an unknown query from validated history."""
        if (
            not isinstance(parsed_query, dict)
            or parsed_query.get("operation") != "unknown"
            or not self.last_query
        ):
            return parsed_query, False

        completed = deepcopy(self.last_query)

        # Keep partial facts that the current question actually supplied.
        metrics = parsed_query.get("metrics") or []
        if metrics:
            completed["metrics"] = list(metrics)
        if parsed_query.get("order") in {"min", "max"}:
            completed["order"] = parsed_query["order"]

        previous_filters = deepcopy(completed.get("filters") or {})
        current_filters = parsed_query.get("filters") or {}
        time_keys = ("start_year", "end_year", "single_year", "after_year", "before_year")
        if any(current_filters.get(key) is not None for key in time_keys):
            for key in time_keys:
                previous_filters[key] = None
            for key in time_keys:
                if current_filters.get(key) is not None:
                    previous_filters[key] = current_filters[key]
        if current_filters.get("album"):
            previous_filters["album"] = current_filters["album"]
        completed["filters"] = previous_filters

        # Only an explicit non-year count may replace the previous count.
        for token in re.findall(r"\b\d+\b", question):
            value = int(token)
            if len(token) != 4 and 1 <= value <= 999:
                completed["number"] = min(value, 50)
                break

        return completed, True

    def update(self, query, result):
        """Remember only validated query fields and entities from real results."""
        self.last_query = query
        if result is None:
            return

        columns = getattr(result, "columns", [])
        if len(result) and "album_name" in columns:
            self.focus_album = str(result.iloc[0]["album_name"])
        if len(result) and "track_name" in columns:
            self.focus_song = str(result.iloc[0]["track_name"])

        if query.get("operation") == "find_similar" and query.get("target"):
            self.focus_song = query["target"]
