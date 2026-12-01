"""Profile-owned VLA semantics, separate from manifest-owned adapter availability."""

import json
from pathlib import Path
import re


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate VLA configuration key: {key}")
        result[key] = value
    return result


def validate_skill_mapping(mapping) -> dict[str, int]:
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("OpenPI must advertise a nonempty manifest skill_to_adapter mapping")
    for name, index in mapping.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid bank skill name: {name!r}")
        if type(index) is not int or index < 0:
            raise ValueError(f"Invalid adapter ID for {name!r}")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Manifest adapter IDs must be unique and contiguous from zero")
    return dict(mapping)


def load_skill_definitions(profile: Path) -> dict[str, dict[str, str]]:
    """Read exactly one JSON fenced block; never infer semantics from model weights."""
    blocks = re.findall(r"^```vla-skills\s*\n(.*?)^```\s*$",
                        profile.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)
    if len(blocks) != 1:
        raise ValueError(f"{profile}: expected exactly one ```vla-skills JSON block")
    payload = json.loads(blocks[0], object_pairs_hook=_unique_object)
    if not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("VLA skill configuration requires version: 1")
    skills = payload.get("skills")
    if not isinstance(skills, dict) or not skills:
        raise ValueError("VLA profile skills must be a nonempty object")
    for name, definition in skills.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not isinstance(definition, dict):
            raise ValueError(f"Invalid semantic skill definition: {name!r}")
        for field in ("bank_skill", "purpose", "preconditions", "instruction", "completion", "recovery"):
            if not isinstance(definition.get(field), str) or not definition[field].strip():
                raise ValueError(f"Skill {name!r} requires nonempty {field!r}")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", definition["bank_skill"]):
            raise ValueError(f"Invalid bank_skill for {name!r}")
    return skills


def validate_available_skills(definitions, mapping) -> None:
    available = validate_skill_mapping(mapping)
    # Profiles may describe a superset, but every loaded adapter needs a semantic definition.
    missing = set(available) - {item["bank_skill"] for item in definitions.values()}
    if missing:
        raise ValueError(f"Loaded bank skills lack profile descriptions/completion criteria: {sorted(missing)}")


def validate_skill_request(parameters, definitions, mapping) -> dict:
    validate_available_skills(definitions, mapping)
    bank = str(parameters.get("skill") or "").strip().lower()
    semantic = str(parameters.get("semantic_skill") or bank).strip().lower()
    if semantic not in definitions:
        raise ValueError(f"Semantic skill {semantic!r} is not defined in the active profile")
    expected = definitions[semantic]["bank_skill"]
    if bank != expected:
        raise ValueError(f"semantic_skill={semantic!r} must route through skill={expected!r}")
    if bank not in mapping:
        raise ValueError(f"Bank skill {bank!r} is unavailable; loaded skills: {sorted(mapping)}")
    return {**parameters, "skill": bank, "semantic_skill": semantic}
