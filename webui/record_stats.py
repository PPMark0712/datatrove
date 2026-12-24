"""Inspect the complete input before offering reusable scores or token counts."""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple


class RecordStats(NamedTuple):
    docs: int = 0
    tokens: int | None = None
    scores: tuple[str, ...] = ()
    gc_components: bool = False


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def metadata(row):
    # Match input_adapter's precedence, including exported top-level columns.
    return {**(row.get("metadata") or {}), **row}


def score_value(meta, score_type):
    if score_type.startswith("gc:") and score_type != "gc:score":
        components = meta.get("normalized_gc")
        return components.get(score_type[3:]) if isinstance(components, dict) else None
    if score_type != "fcd" and not ("normalized_gc" in meta or "gc_score" in meta):
        return None
    from datatrove.pipeline.samplers.selection import score_value as read_score

    return read_score(meta, "fcd" if score_type == "fcd" else "cdf_gc")


@lru_cache(maxsize=128)
def _inspect(files):
    docs = tokens = 0
    has_tokens = has_fcd = has_gc = components = True
    for path, _, _ in files:
        with open(path, encoding="utf-8", errors="replace") as source:
            for line in source:
                if not line.strip():
                    continue
                docs += 1
                if not (has_tokens or has_fcd or has_gc):
                    continue
                try:
                    meta = metadata(json.loads(line))
                except (ValueError, TypeError, AttributeError):
                    # The reader validates document structure when the task runs.
                    meta = {}
                count = meta.get("token_count")
                has_tokens = has_tokens and type(count) is int and 0 <= count <= 2**63 - 1 - tokens
                if has_tokens:
                    tokens += count
                has_fcd = has_fcd and finite(meta.get("fcd_score"))
                has_gc = has_gc and finite(score_value(meta, "cdf_gc"))
                components = components and has_gc and "normalized_gc" in meta
    scores = tuple(k for k, ok in (("fcd", has_fcd), ("cdf_gc", has_gc)) if docs and ok)
    return RecordStats(docs, tokens if docs and has_tokens else None, scores, bool(docs and components))


def record_stats(paths):
    files = []
    for path in paths:
        path = Path(path).resolve()
        info = path.stat()
        files.append((str(path), info.st_mtime_ns, info.st_size))
    return _inspect(tuple(sorted(files)))


def folder_stats(folder):
    return record_stats(Path(folder).glob("*.jsonl"))
