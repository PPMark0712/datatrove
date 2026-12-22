"""Exercise CLI cleaning combinations with real readers, filters and audit writers."""

import json
from collections import deque
from copy import deepcopy

import pytest

from datatrove.pipeline.filters import LanguageFilter
from datatrove.utils.lid import FT176LID
from scripts.data_clean import data_cleaning as cleaning


FINAL = "3_minhash_deduplication/*/4_result/output/*.jsonl"


def records(root, pattern=FINAL):
    return [
        json.loads(line)
        for path in sorted(root.glob(pattern))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


@pytest.fixture
def run_clean(tmp_path, monkeypatch):
    # Keep real operators and rank sharding, without creating a pool per stage.
    def inline_stage(args, stage, pipeline, tasks=None):
        world_size = tasks or args.tasks
        for rank in range(world_size):
            stream = None
            for step in deepcopy(pipeline):
                stream = step(stream, rank, world_size)
            if stream is not None:
                deque(stream, maxlen=0)

    monkeypatch.setattr(cleaning, "run_stage", inline_stage)
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()

    def run(rows, *options):
        with (source / "data.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                print(json.dumps(row), file=out)
        cleaning.main(["--input_path", str(source), "--output_path", str(output), "--tasks", "1", *options])
        return output

    return run


@pytest.mark.parametrize(
    "options,kept,removed",
    [
        ([], {"boundary"}, {"low": "low_language_score", "foreign": "other_language"}),
        (["--no-language-score"], {"boundary", "low"}, {"foreign": "other_language"}),
        (["--no-language-match"], {"boundary", "foreign"}, {"low": "low_language_score"}),
    ],
)
def test_language_checks_use_the_top_prediction(run_clean, monkeypatch, options, kept, removed):
    predictions = {"boundary": ("en", 0.65), "low": ("en", 0.4), "foreign": ("es", 0.8)}

    def predict(self, doc):
        # An English secondary prediction must not match when the score check is off.
        return predictions[doc.id], {"en": 0.15, "es": 0.8}

    monkeypatch.setattr(LanguageFilter, "_requires_dependencies", [])
    monkeypatch.setattr(FT176LID, "predict", predict)
    root = run_clean(
        [{"id": key, "text": "some text"} for key in predictions],
        "--languages", "en", "--no-quality-filter", "--no-minhash", *options,
    )
    assert {row["id"] for row in records(root)} == kept
    excluded = records(root, "1_language_filter/removed/*/*.jsonl")
    assert {row["id"]: row["metadata"]["filter_reason"] for row in excluded} == removed
    assert not (root / "2_quality_filter").exists()
    assert not list(root.glob("3_minhash_deduplication/*/1_signatures"))


@pytest.mark.parametrize(
    "options,expected_texts",
    [
        (["--no-language-filter", "--no-quality-filter"], ["email@example.com", "firstname.lastname@example.org"]),
        (
            [
                "--no-language-match", "--no-language-score", "--no-gopher-repetition",
                "--no-gopher-quality", "--no-fineweb-quality", "--no-pii",
            ],
            ["alice@lab.org", "alice@lab.org"],
        ),
    ],
)
def test_bypass_and_independent_pii(run_clean, monkeypatch, options, expected_texts):
    def unexpected_lid(*args, **kwargs):
        pytest.fail("disabled language rules must not instantiate fastText")

    monkeypatch.setattr(cleaning, "AuditedLanguageFilter", unexpected_lid)
    rows = [{"id": i, "text": "alice@lab.org", "metadata": {"language": "fr"}} for i in range(2)]
    root = run_clean(rows, "--no-minhash", *options)
    output = records(root)
    assert [row["text"] for row in output] == expected_texts
    assert [row["id"] for row in output] == [0, 1]
    assert all(row["metadata"]["language"] == "fr" for row in output)
    assert not (root / "1_language_filter").exists()
    assert not (root / "2_quality_filter").exists()


@pytest.mark.parametrize(
    "rule,text,reason",
    [
        ("gopher-repetition", "a line\na line", "dup_line_frac"),
        ("gopher-quality", "Short.", "gopher_short_doc"),
        ("fineweb-quality", "Missing final punctuation", "line_punct_ratio"),
    ],
)
def test_each_quality_rule_can_run_alone(run_clean, rule, text, reason):
    rules = ("gopher-repetition", "gopher-quality", "fineweb-quality")
    root = run_clean(
        [{"text": text}],
        "--no-language-filter", "--no-minhash", *(f"--no-{name}" for name in rules if name != rule),
    )
    assert not records(root)
    [excluded] = records(root, "2_quality_filter/*/removed/*/*/*.jsonl")
    assert excluded["metadata"]["filter_reason"] == reason


def test_repetition_only_can_process_marker_lines(run_clean):
    root = run_clean(
        [{"text": "----"}], "--no-language-filter", "--no-gopher-quality", "--no-fineweb-quality", "--no-minhash"
    )
    assert [row["text"] for row in records(root)] == ["----"]


def test_minhash_without_language_or_quality_filter(run_clean):
    text = "The hot air balloon landed in a field."
    root = run_clean(
        [{"text": text}, {"text": text}, {"text": "中文和 English 混排的例子。"}],
        "--no-language-filter", "--no-quality-filter",
    )
    assert sorted(row["text"] for row in records(root)) == [text, "中文和 English 混排的例子。"]
    assert all("language" not in row["metadata"] for row in records(root))
    [duplicate] = records(root, "3_minhash_deduplication/*/4_result/removed/*.jsonl")
    assert duplicate["metadata"]["filter_reason"] == "minhash_duplicate"
