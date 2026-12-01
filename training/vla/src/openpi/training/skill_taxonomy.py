"""Validate user-defined skill vocabularies; no fixed expert count."""

import json
import math
from pathlib import Path
import re


def skill_name(value: str) -> str:
    name = value.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name == "all":
        raise ValueError(f"Invalid skill label {value!r}; use a lowercase identifier other than 'all'")
    return name


def validate_skills(values) -> tuple[str, ...]:
    names = tuple(skill_name(value) for value in values)
    if not names or len(names) != len(set(names)):
        raise ValueError("Skills must be nonempty and contain no duplicates")
    return names


def resolve_skills(observed, declared=None) -> tuple[str, ...]:
    actual = validate_skills(sorted(set(observed)))
    if declared is None:
        return actual
    expected = validate_skills(declared)
    if set(actual) != set(expected):
        raise ValueError(
            f"Declared skills do not match annotations: "
            f"undeclared={sorted(set(actual) - set(expected))}, "
            f"without_data={sorted(set(expected) - set(actual))}"
        )
    return expected


def annotation_skills(path: Path, declared=None) -> tuple[str, ...]:
    annotations = json.loads(path.read_text(encoding="utf-8"))
    return resolve_skills(
        [skill_name(segment["primary_action_verb"])
         for episode in annotations.values() for segment in episode["segments"]],
        declared,
    )


def sampling_weights(value: str | None, skills) -> tuple[tuple[str, float], ...]:
    skills = validate_skills(skills)
    if value is None:
        return tuple((name, 1.0 / len(skills)) for name in skills)
    parsed = []
    for item in value.split(","):
        name, separator, weight_text = item.strip().partition("=")
        if not separator:
            raise ValueError("--skill-weights must use comma-separated name=value entries")
        weight = float(weight_text)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Sampling weights must be finite and positive")
        parsed.append((skill_name(name), weight))
    names = validate_skills(name for name, _ in parsed)
    if set(names) != set(skills):
        raise ValueError("--skill-weights must specify exactly: " + ", ".join(skills))
    return tuple(parsed)
