"""Utility functions for Emerge."""

__all__ = ["ensure_dir"]


def __getattr__(name):
    """Keep optional/native helper dependencies lazy for lightweight imports."""
    if name == "ensure_dir":
        from Emerge.utils.helpers import ensure_dir

        return ensure_dir
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
