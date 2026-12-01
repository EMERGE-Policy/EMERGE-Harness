"""Explicit retry selection and diagnostics without changing success semantics."""
import json
from pathlib import Path


def load_retry_manifest(path, specs, previous):
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("episodes") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Retry manifest must contain a nonempty 'episodes' list")
    known = {spec["key"]: spec for spec in specs}
    selected = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each retry entry must contain episode_key and reason")
        key, reason = entry.get("episode_key"), entry.get("reason")
        if not isinstance(key, str) or key not in known:
            raise ValueError(f"Retry episode not in current evaluation plan: {key!r}")
        if key in selected:
            raise ValueError(f"Duplicate retry episode: {key}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Retry reason is required: {key}")
        old = previous.get(key) or previous.get(known[key].get("legacy_key"))
        if old is None or old.get("success"):
            raise ValueError(f"Explicit retry requires an existing unsuccessful result: {key}")
        selected[key] = {
            "reason": reason.strip(), "manifest": str(Path(path).resolve()),
            "previous_attempt_dir": old.get("attempt_dir"),
            "previous_termination_reason": old.get("termination_reason"),
        }
    return selected


def collect_service_errors(workspace):
    """Audit actual structured tool evidence; never infer OOM from generic errors.

    Historical service errors do NOT automatically reclassify a physical failure
    or remove it from the SR denominator.
    """
    errors = []
    for path in sorted((Path(workspace) / "sessions").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                message = json.loads(line)
                if message.get("role") != "tool" or message.get("name") != "delegate_subagent":
                    continue
                result = json.loads(message.get("content", ""))
                error = result.get("service_error")
                if isinstance(error, dict) and error.get("code"):
                    errors.append({"agent": result.get("agent_name"),
                                   "timestamp": message.get("timestamp"), **error})
            except (ValueError, TypeError, AttributeError):
                continue
    return errors
