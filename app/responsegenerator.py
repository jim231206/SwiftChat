"""Natural-language presentation of already computed query results.

This module never parses the question or recalculates data. The dataframe or
comparison produced by metrics.py remains the single source of truth.
"""

import json

import pandas as pd
import ollama

from config import COMPARISON_PROPERTIES, SONG_COMPARISON_PROPERTIES


def _result_payload(result):
    if isinstance(result, pd.DataFrame):
        return result.to_dict(orient="records")
    return result


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def _clean_model_answer(answer):
    """Remove common instruction-echo preambles from a model response."""
    lines = answer.strip().splitlines()
    if lines and lines[0].casefold().startswith((
        "here is a natural language",
        "here's a natural language",
        "natural language version",
    )):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines.pop(0)
    return "\n".join(lines).strip()


def _fallback_answer(question, query, result):
    """Produce a concise grounded answer when Ollama is unavailable."""
    operation = query.get("operation")

    if operation == "trend" and isinstance(result, pd.DataFrame) and not result.empty:
        metric = (query.get("metrics") or ["value"])[0]
        label_column = "album_name" if query.get("group_by") == "album" else "year"
        first, last = result.iloc[0], result.iloc[-1]
        first_value, last_value = float(first[metric]), float(last[metric])
        first_label, last_label = first[label_column], last[label_column]
        if label_column == "year":
            first_label, last_label = int(first_label), int(last_label)
        if last_value > first_value:
            direction = "increased"
        elif last_value < first_value:
            direction = "decreased"
        else:
            direction = "remained unchanged"
        return (
            f"Average {metric} {direction} overall from {first_label} "
            f"({first_value:.3f}) to {last_label} ({last_value:.3f})."
        )

    if operation == "fit" and isinstance(result, pd.DataFrame) and not result.empty:
        name_column = "album_name" if query.get("target_type") == "album" else "track_name"
        names = result[name_column].astype(str).tolist()
        metric = (query.get("metrics") or ["the requested metric"])[0]
        question_text = question.casefold().strip()
        if question_text.startswith(("is ", "are ", "was ", "were ")):
            candidates = sorted(
                (name for name in names if name.casefold() in question_text),
                key=len,
                reverse=True,
            )
            if candidates:
                candidate = candidates[0]
                best = names[0]
                value = result.iloc[0].get(metric)
                if candidate.casefold() == best.casefold():
                    return (
                        f"Yes. {candidate} ranks first for the requested criterion "
                        f"with an average {metric} of {value}."
                    )
                return (
                    f"No. {candidate} does not rank first; {best} does, "
                    f"with an average {metric} of {value}."
                )
        if len(names) == 1:
            return f"The result is {names[0]}, based on {metric}."
        return f"The top results are {', '.join(names)}, based on {metric}."

    if operation == "find_similar" and isinstance(result, pd.DataFrame) and not result.empty:
        names = result["track_name"].astype(str).tolist()
        target = query.get("target")
        target_text = f" to {target}" if target else ""
        return f"The most similar songs{target_text} are {', '.join(names)}."

    if operation == "compare" and isinstance(result, dict) and len(result) == 2:
        first, second = list(result)
        property_name = query.get("property")
        property_map = {**COMPARISON_PROPERTIES, **SONG_COMPARISON_PROPERTIES}
        if property_name in property_map:
            field, label = property_map[property_name]
            value1, value2 = result[first][field], result[second][field]
            relation = query.get("relation")
            if relation == "less_than":
                winner = first if value1 < value2 else second
            else:
                winner = first if value1 > value2 else second
            return (
                f"{winner} has the requested {label}. "
                f"{first}: {value1}; {second}: {value2}."
            )
        if query.get("target_type") == "album":
            examples = (("songs", "songs"), ("valence", "average valence"), ("energy", "average energy"))
        else:
            examples = (("valence", "valence"), ("energy", "energy"), ("duration_ms", "duration"))
        first_values = []
        second_values = []
        for field, label in examples:
            if field in result[first] and field in result[second]:
                value1, value2 = result[first][field], result[second][field]
                if field == "songs":
                    first_values.append(f"{int(value1)} songs")
                    second_values.append(f"{int(value2)} songs")
                else:
                    first_values.append(f"{label} {float(value1):.3f}")
                    second_values.append(f"{label} {float(value2):.3f}")
        return (
            f"For example, {first} has {', '.join(first_values)}, while {second} has "
            f"{', '.join(second_values)}. No overall winner is defined because no single "
            "comparison criterion was requested."
        )

    return "The query ran successfully, but no concise answer could be generated."


def generate_natural_response(question, query, result, use_ai=True):
    """Verbalize a computed result without allowing the model to alter it."""
    fallback = _fallback_answer(question, query, result)
    if query.get("operation") == "trend":
        return fallback
    if not use_ai:
        return fallback

    prompt = f'''Rewrite the GROUND-TRUTH ANSWER naturally in 1-3 sentences.
Preserve its Yes/No conclusion, winner, ranking, names, and numbers exactly.
Use only the ground-truth answer and computed result. Do not add claims, calculate, infer, change rankings, or mention JSON.
Return only the answer itself, with no introduction or commentary about the task.
If no comparison criterion was requested, you may mention the supplied example statistics, but do not choose an overall winner.
Answer in the same language as the user's question. Use song and album names exactly as provided.

GROUND-TRUTH ANSWER:
{fallback}

USER QUESTION:
{question}

VALIDATED QUERY:
{_json_text(query)}

COMPUTED RESULT:
{_json_text(_result_payload(result))}
'''
    try:
        response = ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}],
        )
        answer = _clean_model_answer(response["message"]["content"])
        if not answer:
            return fallback
        fallback_polarity = fallback.split(".", 1)[0].casefold()
        if fallback_polarity in {"yes", "no"}:
            answer_polarity = answer.lstrip().split(None, 1)[0].rstrip(".,!:").casefold()
            if answer_polarity != fallback_polarity:
                return fallback
        if query.get("operation") == "fit" and isinstance(result, pd.DataFrame):
            name_column = "album_name" if query.get("target_type") == "album" else "track_name"
            expected_names = result[name_column].astype(str).tolist()
            answer_text = answer.casefold()
            if any(name.casefold() not in answer_text for name in expected_names):
                return fallback
        if query.get("operation") == "find_similar" and isinstance(result, pd.DataFrame):
            expected_names = result["track_name"].astype(str).tolist()
            answer_text = answer.casefold()
            if any(name.casefold() not in answer_text for name in expected_names):
                return fallback
        if query.get("operation") == "compare" and not query.get("property"):
            winner_language = ("winner", "wins", "takes the lead", "better", "best")
            answer_without_safe_phrase = answer.casefold().replace("no overall winner", "")
            if any(phrase in answer_without_safe_phrase for phrase in winner_language):
                return fallback
        return answer
    except Exception:
        return fallback
