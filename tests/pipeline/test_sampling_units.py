"""Corpus-wide sampling budgets, score alignment and the four standalone CLIs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from datatrove.data import Document
from datatrove.pipeline.cdf_gc.cdf_sampler import GC_COMPONENTS
from datatrove.pipeline.samplers.selection import SamplingRows, score_value, select_documents
from datatrove.pipeline.samplers.workflow import get_args


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/sample"
METHODS = ("random", "hard", "cdf", "hard_cdf")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("direction", ["high", "low"])
def test_budgets_preserve_whole_records_and_seed(method, direction):
    scores = [i // 3 for i in range(100)]
    options = dict(method=method, direction=direction, seed=123)
    mask = select_documents(scores, [1] * 100, sample_rate=0.29, **options)
    assert mask.sum() == 29
    np.testing.assert_array_equal(mask, select_documents(scores, [1] * 100, sample_rate=0.29, **options))
    counts = np.array([7, 4, 2, 8] * 25)
    selected = select_documents(scores, counts, sample_rate=0.75, **options)
    remaining = int(counts.sum() * 0.75) - counts[selected].sum()
    assert 0 <= remaining < counts[~selected].min()
    assert select_documents(scores, counts, sample_rate=1, **options).all()
    assert not select_documents(scores, counts, sample_rate=0.001, **options).any()


def test_hard_priority_and_combined_quota():
    scores = [4, 2, 1, 3, 5, 0]
    sizes = [1] * len(scores)
    high = select_documents(scores, sizes, "hard", 0.5)
    low = select_documents(scores, sizes, "hard", 0.5, "low")
    assert np.flatnonzero(high).tolist() == [0, 3, 4]
    assert np.flatnonzero(low).tolist() == [1, 2, 5]
    assert select_documents(scores, sizes, "hard_cdf", 0.5, hard_ratio=0.7)[[0, 4]].all()
    np.testing.assert_array_equal(high, select_documents(scores, sizes, "hard_cdf", 0.5, hard_ratio=1))
    pure = select_documents(scores, sizes, "cdf", 0.5)
    np.testing.assert_array_equal(pure, select_documents(scores, sizes, "hard_cdf", 0.5, hard_ratio=0))
    # Keep the next fitting document if the highest score exceeds the token budget.
    over = select_documents([1, 2, 3], [2, 3, 9], "hard", 0.3)
    assert np.flatnonzero(over).tolist() == [1]


def test_cdf_favors_preferred_side_and_treats_equal_scores_equally():
    def trials(scores, direction):
        return np.sum([select_documents(scores, [1] * 4, "cdf", 0.25, direction, seed=i) for i in range(400)], axis=0)

    for direction, preference in (("high", 1), ("low", -1)):
        draws = trials([0, 1, 2, 3], direction)
        assert preference * (draws[3] - draws[0]) > 50
    tied = trials([1] * 4, "high")
    assert max(tied) - min(tied) < 50


@pytest.mark.parametrize("value", [None, -1, 1.5, True, float("nan"), "3"])
def test_token_sampling_requires_valid_counts(value):
    row = Document("doc", "id", metadata={"token_count": value})
    with pytest.raises(ValueError, match="token_count"):
        list(SamplingRows("none", "token").aligned([row], 0))


def test_invalid_budget_or_score_rejected():
    for rate in (0, -1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            select_documents([1], [1], "hard", rate)
    with pytest.raises(ValueError, match="positive"):
        select_documents([0], [0], "random", 0.2)
    with pytest.raises(ValueError, match="finite"):
        select_documents([float("nan")], [1], "hard", 0.5)
    with pytest.raises(ValueError, match="signed 64-bit"):
        select_documents([1, 2, 3], [2**63 - 1] * 3, "hard", 0.5)


def test_cli_defaults_and_legacy_options(tmp_path, monkeypatch):
    data = tmp_path / "dataset"
    cmd = ["sample.py", "--input_path", str(data), "--sample_rate", "0.2", "--output_path", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", cmd)
    args = get_args("hard_cdf")
    assert (args.hard_ratio, args.direction, args.unit, args.seed) == (0.5, "high", "doc", 42)
    assert get_args("random").score_source == "none"
    assert get_args("cdf").method == "cdf"
    legacy = ["--hard_sample_ratio", "0.4", "--token_count_path", "counts", "--lower_is_better"]
    monkeypatch.setattr(sys, "argv", cmd + legacy)
    args = get_args("cdf")
    assert (args.method, args.hard_ratio, args.token_path, args.direction) == ("hard_cdf", 0.4, "counts", "low")
    monkeypatch.setattr(sys, "argv", [*cmd[:-1], str(data / "result")])
    with pytest.raises(SystemExit):
        get_args("random")


def test_rank_checks_and_legacy_numeric_text(tmp_path):
    reader = SamplingRows("fcd", "doc", score_path=str(tmp_path))
    path = tmp_path / "00000.txt"
    path.write_text("0.3\n")
    reader.check_ranks(1)
    assert list(reader.aligned([Document("doc", "id")], 0))[0][1] == 0.3
    with pytest.raises(ValueError, match="each of 2 ranks"):
        reader.check_ranks(2)
    (tmp_path / "00001.txt").write_text("0.6\n")
    with pytest.raises(ValueError, match="each of 1 ranks"):
        reader.check_ranks(1)
    reader.check_ranks(2)
    (tmp_path / "00000.json").write_text("[0.1]")
    with pytest.raises(ValueError, match="each of 2 ranks"):
        reader.check_ranks(2)


def test_token_files_must_match_even_with_existing_metadata(tmp_path):
    reader = SamplingRows("none", "token", token_path=str(tmp_path))
    for values in ([], [None], [4], [3, 3]):
        (tmp_path / "00000.json").write_text(json.dumps(values))
        with pytest.raises(ValueError, match="mismatch|misaligned"):
            list(reader.aligned([Document("doc", "id", metadata={"token_count": 3})], 0))


def test_inline_invalid_components_do_not_fall_back_to_stale_gc_score():
    for values in (None, {}, dict.fromkeys(GC_COMPONENTS, 0.1), dict.fromkeys(GC_COMPONENTS, float("nan"))):
        assert score_value({"normalized_gc": values, "gc_score": 0.9}, "cdf_gc") is None


def test_inline_and_external_gc_without_gpu(tmp_path):
    normalized = dict.fromkeys(GC_COMPONENTS, 0.6)
    gc = {"normalized_gc": normalized, "token_count": 8}
    score_file = tmp_path / "00000.jsonl"
    score_file.write_text(json.dumps(gc) + "\n", encoding="utf-8")
    row = Document("doc", "id", metadata={"fcd_score": 0.4})
    reader = SamplingRows("cdf_gc", "token", score_path=str(tmp_path))
    (annotated, score, size), = reader.aligned([row], 0)
    assert score == pytest.approx(0.6)
    assert size == 8
    assert annotated.metadata["gc_score"] == score
    assert list(SamplingRows("fcd", "doc").aligned([row], 0))[0][1] == 0.4
    assert list(SamplingRows("cdf_gc", "doc").aligned([row], 0))[0][1] == score
    del row.metadata["normalized_gc"]
    assert list(SamplingRows("cdf_gc", "doc").aligned([row], 0))[0][1] == score
    row.metadata["normalized_gc"] = dict.fromkeys(GC_COMPONENTS, 0.4)
    with pytest.raises(ValueError, match="mismatch"):
        list(reader.aligned([row], 0))


def test_sidecar_length_and_value_checks(tmp_path):
    row = Document("doc", "id", metadata={"fcd_score": 1})
    reader = SamplingRows("fcd", "doc", score_path=str(tmp_path))
    for values in ([], [1, 2], [None], [2], [float("nan")]):
        (tmp_path / "00000.json").write_text(json.dumps(values), encoding="utf-8")
        with pytest.raises(ValueError):
            list(reader.aligned([row], 0))


@pytest.mark.parametrize("method", METHODS)
def test_cli_global_budget_and_alignment(tmp_path, method):
    data, scores, tokens, output = (tmp_path / name for name in ("data", "scores", "tokens", "output"))
    for path in (data, scores, tokens):
        path.mkdir()
    for rank, count in enumerate([3, 1]):
        records = [{"text": f"{rank}-{i}", "id": i, "metadata": {"from": rank}} for i in range(count)]
        (data / f"{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        (scores / f"{rank:05d}.json").write_text(json.dumps([rank + i * 0.1 for i in range(count)]), encoding="utf-8")
        (tokens / f"{rank:05d}.json").write_text(json.dumps([5] * count), encoding="utf-8")
    cmd = [
        sys.executable, str(SCRIPTS / f"{method}_sample.py"),
        "--input_path", str(data), "--output_path", str(output), "--tasks", "2", "--workers", "1",
        "--sample_rate", "0.5", "--unit", "token", "--token_path", str(tokens), "--seed", "11",
    ]
    if method != "random":
        cmd.extend(["--score_source", "fcd", "--score_path", str(scores)])
    if method == "hard_cdf":
        cmd.extend(["--direction", "low", "--hard_ratio", "0.5"])
    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode == 0, result.stderr
    rows = [
        json.loads(line)
        for file in sorted((output / "result").glob("*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert sum(row["metadata"]["token_count"] for row in rows) == 10
    if method == "hard":
        assert [row["text"] for row in rows] == ["0-2", "1-0"]
    if method == "hard_cdf":
        assert rows[0]["text"] == "0-0"
    if method != "random":
        for row in rows:
            assert row["metadata"]["fcd_score"] == row["metadata"]["from"] + row["id"] * 0.1
    for path in (output / "logs", output / "logs/counter"):
        assert json.loads((path / "executor.json").read_text(encoding="utf-8"))["tasks"] == 2
        assert {p.name for p in (path / "completions").iterdir()} == {"00000", "00001"}
    if method == "hard":
        # A new budget may leave a previously populated rank empty.
        cmd[cmd.index("--sample_rate") + 1] = "0.05"
        rerun = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        assert rerun.returncode == 0, rerun.stderr
        assert [(output / f"result/{i:05d}.jsonl").stat().st_size for i in range(2)] == [0, 0]
