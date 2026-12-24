"""Plan a single sample across all ranks, retaining complete documents in input order."""

import json
import math
from decimal import Decimal
from itertools import zip_longest

import numpy as np

from datatrove.data import DocumentsPipeline
from datatrove.io import get_datafolder
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.cdf_gc.cdf_sampler import GC_COMPONENTS, gc_score


MAX_TOKEN_COUNT = np.iinfo(np.int64).max


def _take(order, sizes, budget, selected):
    """Skip oversized documents instead of splitting one or overspending the budget."""
    if sizes is None:
        # A document budget is a plain slice, even for millions of rows.
        selected[order[:budget]] = True
        return min(len(order), budget)
    remaining = budget
    for i in order:
        if remaining == 0:
            break
        if sizes[i] <= remaining:
            selected[i] = True
            remaining -= sizes[i]
    return budget - remaining


def _cdf_order(order, scores, sizes, rng):
    # Scores are sorted from least to most preferred. Ties share the same
    # right-continuous empirical CDF, weighted by the selected unit.
    cumulative = np.arange(1, len(order) + 1) if sizes is None else np.cumsum(sizes[order])
    ordered = scores[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    mass = np.repeat(cumulative[ends], np.diff(np.r_[-1, ends]))
    # An exponential race gives weighted draws without replacement. The
    # common CDF denominator cancels, even when the sample rate exceeds 50%.
    arrival = np.full(len(order), np.inf)
    np.divide(rng.exponential(size=len(order)), mass, out=arrival, where=mass > 0)
    return order[np.argsort(arrival)]


def select_documents(scores, sizes, method, sample_rate, direction="high", hard_ratio=0.5, seed=42):
    """Return a global row mask. Use unit sizes for docs or document lengths for tokens."""
    if method not in ("random", "hard", "cdf", "hard_cdf") or direction not in ("high", "low"):
        raise ValueError("Unknown sampling strategy or score direction")
    if not 0 < sample_rate <= 1 or not 0 <= hard_ratio <= 1:
        raise ValueError("Expected 0 < sample_rate <= 1 and 0 <= hard_ratio <= 1")
    scores, sizes = np.asarray(scores, dtype=np.float64), np.asarray(sizes)
    if scores.ndim != 1 or sizes.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per document")
    if len(sizes) and (sizes.dtype.kind not in "iu" or np.any(sizes < 0)):
        raise ValueError("Expected nonnegative integer document sizes")
    # Reject counts outside the integer range used by both the rank files and CDF.
    if len(sizes) and int(sizes.max()) > MAX_TOKEN_COUNT // len(sizes) and sum(map(int, sizes)) > MAX_TOKEN_COUNT:
        raise ValueError("Total token count exceeds the signed 64-bit limit")
    total = int(sizes.sum())
    if len(sizes) and total <= 0:
        raise ValueError("The token budget requires a positive total token count")
    sizes = None if np.all(sizes == 1) else sizes.astype(np.int64, copy=False)
    budget = int(total * Decimal(str(sample_rate)))
    if budget == total:
        return np.ones(len(scores), dtype=bool)
    rng = np.random.default_rng(seed)
    selected = np.zeros(len(scores), dtype=bool)
    if method == "random":
        _take(rng.permutation(len(scores)), sizes, budget, selected)
        return selected

    order = np.argsort(-scores if direction == "high" else scores, kind="stable")
    if method == "hard":
        _take(order, sizes, budget, selected)
        return selected
    if method == "hard_cdf":
        quota = int(budget * Decimal(str(hard_ratio)))
        budget -= _take(order, sizes, quota, selected)
        order = order[~selected[order]]
    if budget:
        _take(_cdf_order(order[::-1], scores, sizes, rng), sizes, budget, selected)
    return selected


def _rank_values(folder, rank, gc=False):
    """Read JSON arrays from FCD / token counting, or the per-document GC rows."""
    name = f"{rank:05d}"
    if gc and folder.isfile(name + ".jsonl"):
        with folder.open(name + ".jsonl", "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
        return
    if not folder.isfile(name + ".json") and folder.isfile(name + ".txt"):
        with folder.open(name + ".txt", "rt", encoding="utf-8") as stream:
            for line in stream:
                yield int(line) if line.strip().isdecimal() else float(line)
        return
    with folder.open(name + ".json", "rt", encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, list):
        raise ValueError(f"Expected an array in {name}.json")
    yield from values


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def score_value(metadata, source):
    """Read a usable inline score without mutating the record or starting a model."""
    if source == "fcd":
        value = metadata.get("fcd_score")
    elif source == "cdf_gc":
        value = metadata.get("gc_score")
        if "normalized_gc" in metadata:
            components = metadata["normalized_gc"]
            if not isinstance(components, dict) or not all(_finite(components.get(key)) for key in GC_COMPONENTS):
                return None
            combined = gc_score(components)
            if "gc_score" in metadata and (not _finite(value) or not math.isclose(value, combined)):
                return None
            value = combined
    else:
        return None
    return value if _finite(value) else None


def _attach_score(metadata, source, external):
    key = "fcd_score" if source == "fcd" else "gc_score"
    if isinstance(external, dict) and source == "cdf_gc":
        for field in ("normalized_gc", "org_gc", "gc_score"):
            if field in external:
                if field in metadata and metadata[field] != external[field]:
                    raise ValueError(f"GC {field} mismatch")
                metadata[field] = external[field]
        if "token_count" in external:
            metadata.setdefault("token_count", external["token_count"])
        if "normalized_gc" not in external and key not in external:
            raise ValueError("Missing GC score")
    elif external is not None:
        if key in metadata and external != metadata[key]:
            raise ValueError(f"{key} mismatch")
        metadata[key] = external
    score = score_value(metadata, source)
    if score is None:
        raise ValueError(f"Invalid or missing {key}")
    metadata[key] = score
    return score


class SamplingRows:
    """Resolve the selected score and unit, checking all rank/row boundaries."""

    def __init__(self, score_source, unit, score_path=None, token_path=None):
        if unit not in ("doc", "token") or score_source not in ("none", "fcd", "cdf_gc"):
            raise ValueError("Unknown sampling unit or score source")
        self.score_source = score_source
        self.unit = unit
        self.scores = get_datafolder(score_path) if score_path and score_source != "none" else None
        self.tokens = get_datafolder(token_path) if token_path else None

    def check_ranks(self, tasks):
        expected = {f"{rank:05d}" for rank in range(tasks)}
        for folder in (self.scores, self.tokens):
            if folder is None:
                continue
            suffixes = {"json", "txt"}
            if folder is self.scores and self.score_source == "cdf_gc":
                suffixes.add("jsonl")
            files = (path.rpartition(".") for path in folder.list_files(recursive=False))
            actual = [name for name, _, ext in files if name.isdecimal() and ext in suffixes]
            if len(actual) != tasks or set(actual) != expected:
                raise ValueError(f"Expected exactly one score or count file for each of {tasks} ranks in {folder.path}")

    def aligned(self, data, rank):
        sources = [data]
        if self.scores:
            sources.append(_rank_values(self.scores, rank, self.score_source == "cdf_gc"))
        if self.tokens:
            sources.append(_rank_values(self.tokens, rank))
        for row, records in enumerate(zip_longest(*sources), 1):
            if any(value is None for value in records):
                raise ValueError(f"Missing or misaligned sampling data in rank {rank}, row {row}")
            doc = records[0]
            metadata = doc.metadata
            try:
                if self.tokens:
                    if "token_count" in metadata and metadata["token_count"] != records[-1]:
                        raise ValueError("token_count mismatch")
                    metadata["token_count"] = records[-1]
                score = 0
                if self.score_source != "none":
                    score = _attach_score(metadata, self.score_source, records[1] if self.scores else None)
                size = metadata.get("token_count") if self.unit == "token" or self.tokens else 1
                if type(size) is not int or not 0 <= size <= MAX_TOKEN_COUNT:
                    raise ValueError("Invalid or missing token_count")
            except ValueError as exc:
                raise ValueError(f"Rank {rank}, row {row}: {exc}") from exc
            yield doc, score, size if self.unit == "token" else 1


class SamplingIndex(PipelineStep):
    """Index just the score and size. Never hold the corpus text in memory."""

    type = "Sampler"
    name = "Sampling index"

    def __init__(self, rows, folder):
        super().__init__()
        self.rows = rows
        self.folder = get_datafolder(folder)

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1):
        with self.track_time():
            values = ((score, size) for _, score, size in self.rows.aligned(data, rank))
            index = np.fromiter(values, dtype=[("score", "f8"), ("size", "i8")])
            with self.folder.open(f"{rank:05d}.npy", "wb") as stream:
                np.save(stream, index, allow_pickle=False)

    def plan(self, tasks, **options):
        shards = []
        for rank in range(tasks):
            with self.folder.open(f"{rank:05d}.npy", "rb") as stream:
                shards.append(np.load(stream, allow_pickle=False))
        offsets = np.cumsum([0] + [len(shard) for shard in shards])
        index = np.concatenate(shards)
        del shards
        selected = select_documents(index["score"], index["size"], **options)
        for rank in range(tasks):
            mask = selected[offsets[rank] : offsets[rank + 1]]
            with self.folder.open(f"{rank:05d}.mask", "wb") as stream:
                stream.write(mask.tobytes())


class ApplySelection(PipelineStep):
    """Read only this rank's mask, keeping the original order and metadata."""

    type = "Sampler"
    name = "Apply selection"

    def __init__(self, rows, folder):
        super().__init__()
        self.rows = rows
        self.folder = get_datafolder(folder)

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1):
        with self.folder.open(f"{rank:05d}.mask", "rb") as stream:
            mask = stream.read()
        for (doc, _, _), keep in zip(self.rows.aligned(data, rank), mask, strict=True):
            if keep:
                yield doc
