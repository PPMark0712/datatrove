"""Token counting with a local tokenizer and no pretrained model downloads."""

import json
import sys

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from scripts.calc_score import count_tokens


def run_count(monkeypatch, source, output, tokenizer, *args):
    monkeypatch.setattr(
        sys, "argv",
        ["count_tokens.py", "--input_path", str(source), "--output_path", str(output),
         "--tokenizer_path", str(tokenizer), "--workers", "1", "--tasks", "2", *args],
    )
    count_tokens.main()


@pytest.fixture
def tokenizer_path(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def test_preserve_scores_empty_shards_and_names(tmp_path, tokenizer_path, monkeypatch):
    source, output = tmp_path / "input", tmp_path / "count"
    source.mkdir()
    rows = [
        {"id": 0, "text": "one two three", "token_count": 88, "metadata": {"fcd_score": 0.7, "token_count": 88}},
        {"id": 0, "text": "语料", "gc_score": 0.3, "topic": "A"},
    ]
    first = source / "B.jsonl"
    first.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (source / "a.jsonl").touch()
    run_count(monkeypatch, source, output, tokenizer_path)
    dest = output / "annotated"
    assert (dest / "a.jsonl").read_bytes() == b""
    assert [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()] == rows
    annotated = [json.loads(line) for line in (dest / "B.jsonl").read_text(encoding="utf-8").splitlines()]
    assert annotated == [
        {**rows[0], "token_count": 3, "metadata": {"token_count": 3, "fcd_score": 0.7}},
        {**rows[1], "metadata": {"token_count": 1}},
    ]
    assert json.loads((output / "token_count/00000.json").read_text()) == [3, 1]
    assert json.loads((output / "token_count/00001.json").read_text()) == []
    assert (output / "logs/count_tokens/completions/00001").is_file()
    with pytest.raises(ValueError, match="must be separate"):
        run_count(monkeypatch, dest, output, tokenizer_path, "--rerun")
    assert (dest / "B.jsonl").stat().st_size > 0


def test_count_array_follows_rank_order_and_limit(tmp_path, tokenizer_path, monkeypatch):
    source, output = tmp_path / "input", tmp_path / "count"
    source.mkdir()
    for index, text in enumerate(["one", "one two", "one two three", "four", "five"]):
        (source / f"{index}.jsonl").write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    run_count(monkeypatch, source, output, tokenizer_path, "--limit", "2")
    assert json.loads((output / "token_count/00000.json").read_text()) == [1, 3]
    assert json.loads((output / "token_count/00001.json").read_text()) == [2, 1]
    assert (output / "annotated/4.jsonl").read_bytes() == b""


@pytest.mark.parametrize("text", ["", "  ", None])
def test_reject_unreadable_documents_before_counting(text):
    with pytest.raises(ValueError, match="non-empty text in a.jsonl, row 2"):
        list(count_tokens.documents(["\n", json.dumps({"text": text})], "a.jsonl"))


def test_reject_missing_tokenizer(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_count(monkeypatch, tmp_path, tmp_path / "count", tmp_path / "absent.json")
    assert not (tmp_path / "count").exists()
