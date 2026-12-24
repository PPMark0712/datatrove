"""Exercise CDF-GC score reuse without installing LTP or accessing a GPU."""

import json
import sys

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from datatrove.data import Document
from datatrove.pipeline.cdf_gc import GcAnnotator, gc_calculator, scoring
from datatrove.pipeline.samplers.workflow import run_sampling
from scripts.calc_score import calc_gc, count_tokens
from scripts.data_select import cdf_gc


def run_cli(monkeypatch, source, output, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        ["cdf_gc.py", "--input_path", str(source), "--output_path", str(output), "--workers", "1", *args],
    )
    cdf_gc.main()


class StubDependencyParser:
    def __init__(self, *args, **kwargs):
        pass

    def predict(self, text):
        if text == "。":
            return []
        if text == "𠮷":
            return [{"words": [text], "dep_labels": ["HED"], "parents": [-1]}]
        return [{"dep_labels": ["SBV", "HED"], "parents": [1, -1]}]


@pytest.mark.parametrize("options", [[], ["--score-only"]])
def test_gc_reuses_document_token_counts_without_tokenizer(tmp_path, monkeypatch, options):
    monkeypatch.setattr(gc_calculator, "DependencyParser", StubDependencyParser)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    source, output = tmp_path / "source", tmp_path / "score"
    source.mkdir()
    row = {"text": "测试内容", "metadata": {"token_count": 314, "fcd_score": 0.2}}
    (source / "test.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv",
        ["calc_gc.py", "--input_path", str(source), "--output_path", str(output),
         "--workers", "1", "--tasks", "1", "--gpu_count", "1", "--reuse_tokens", *options],
    )
    calc_gc.main()
    annotated = json.loads((output / "annotated/00000.jsonl").read_text(encoding="utf-8"))
    assert annotated["metadata"]["token_count"] == 314
    assert annotated["metadata"]["fcd_score"] == 0.2
    assert "gc_score" in annotated["metadata"]
    assert not (output / "2_sampling").exists()


def test_count_score_and_sample_keep_rank_and_row_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(gc_calculator, "DependencyParser", StubDependencyParser)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    text = tmp_path / "source"
    text.mkdir()
    for name, rows in [("B", ["中文 语料", "甲 乙 丙"]), ("a", []), ("c", ["独立 计数"])]:
        with (text / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({
                    "text": row, "gc_score": 2, "token_count": 999, "fcd_score": 0.6,
                    "metadata": {"gc_score": 3, "org_gc": {}, "normalized_gc": {}},
                }) + "\n")
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    tokens, gc, sample = tmp_path / "tokens", tmp_path / "gc", tmp_path / "sample"

    def cli(script, source, output, *args):
        monkeypatch.setattr(sys, "argv", [
            script, "--input_path", str(source), "--output_path", str(output),
            "--tasks", "3", "--workers", "1", *args,
        ])

    cli("count_tokens.py", text, tokens, "--tokenizer_path", str(path))
    count_tokens.main()
    cli("calc_gc.py", tokens / "annotated", gc, "--reuse_tokens", "--score-only", "--language", "zh",
        "--gpu_count", "1", "--workers_per_gpu", "1", "--ltp_model_path", "stub")
    calc_gc.main()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    cli("hard_cdf_sample.py", gc / "annotated", sample, "--unit", "token", "--sample_rate", "1",
        "--score_source", "cdf_gc", "--score_path", str(gc / "1_gc_data/6_normalized_gc"),
        "--token_path", str(tokens / "token_count"))
    run_sampling("hard_cdf")

    for rank, counts in enumerate([[2, 3], [], [2]]):
        result = (sample / f"result/{rank:05d}.jsonl").read_text(encoding="utf-8")
        metadata = [json.loads(line)["metadata"] for line in result.splitlines()]
        assert [meta["token_count"] for meta in metadata] == counts
        for meta in metadata:
            assert meta["fcd_score"] == 0.6
            assert len(meta["org_gc"]) == len(meta["normalized_gc"]) == 5
            assert meta["gc_score"] == pytest.approx(sum(meta["normalized_gc"].values()) / 5)


@pytest.mark.parametrize("token_count", [None, -1, 2.5, True, "100"])
def test_gc_rejects_invalid_cached_counts(token_count):
    with pytest.raises(ValueError, match="token_count"):
        scoring.counted_input(None, {"text": "sample", "token_count": token_count}, "test", 0)


@pytest.mark.parametrize("gpu_count", ["0", "3"])
def test_gc_rejects_gpu_count_outside_deployment(gpu_count, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    with pytest.raises(SystemExit):
        calc_gc.get_args(["--input_path", "in", "--output_path", "out", "--reuse_tokens", "--gpu_count", gpu_count])


@pytest.mark.parametrize("devices", ["", "-1", "0,0", "1,01", "0,,1", "0,-1,1"])
def test_reject_invalid_gpu_list(devices, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    with pytest.raises(SystemExit):
        calc_gc.get_args(["--input_path", "in", "--output_path", "out", "--reuse_tokens"])


@pytest.mark.parametrize("tasks,workers,cards,per_gpu,expected", [(8, 2, 2, 3, 2), (2, 8, 2, 3, 2), (8, 8, 1, 3, 3)])
def test_gc_parallelism_limits(tmp_path, monkeypatch, tasks, workers, cards, per_gpu, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    runs = []

    class SpyExecutor:
        def __init__(self, **options):
            runs.append(options)

        def run(self):
            pass

    monkeypatch.setattr(scoring, "LocalPipelineExecutor", SpyExecutor)
    args = calc_gc.get_args([
        "--input_path", str(tmp_path / "data"), "--output_path", str(tmp_path), "--reuse_tokens",
        "--tasks", str(tasks), "--workers", str(workers), "--gpu_count", str(cards), "--workers_per_gpu", str(per_gpu),
    ])
    scoring.score_documents(args, str(tmp_path / "gc"), str(tmp_path / "normalized"), str(tmp_path / "annotated"))
    assert runs[0]["workers"] == expected
    assert runs[0]["pipeline"][1].n_gpus == cards
    assert all(run["workers"] <= workers for run in runs)


def test_score_then_sample_without_models(tmp_path, monkeypatch):
    monkeypatch.setattr(gc_calculator, "DependencyParser", StubDependencyParser)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tokenizer))
    source, scoring, sampling = tmp_path / "data", tmp_path / "scores", tmp_path / "samples"
    source.mkdir()
    # Keep an empty rank between non-empty ranks to detect accidental reindexing.
    for name, content in [("a", ["。", "𠮷"]), ("b", []), ("c", ["我们学习"])]:
        (source / f"{name}.jsonl").write_text(
            "".join(json.dumps({"text": text, "metadata": {"rank": 7, "source": name}}) + "\n" for text in content),
            encoding="utf-8",
        )

    run_cli(monkeypatch, source, scoring, "--score-only", "--tasks", "3", "--tokenizer_path", str(tokenizer))
    assert not (scoring / "2_sampling").exists()
    # This character cannot be represented by Windows' default CP936 encoding.
    for stage in ("1_dependency_parsing", "2_part_of_speech_predicting"):
        assert "𠮷" in (scoring / "1_gc_data" / stage / "00000.jsonl").read_text(encoding="utf-8")
    normalized = scoring / "1_gc_data/6_normalized_gc"
    annotated = scoring / "annotated"
    shards = [f"{i:05d}.jsonl" for i in range(3)]
    assert sorted(file.name for file in annotated.iterdir()) == shards
    assert not (annotated / shards[1]).read_bytes()
    last = json.loads((annotated / shards[2]).read_text(encoding="utf-8"))
    assert last["text"] == "我们学习"
    assert last["metadata"]["source"] == "c"
    assert last["metadata"]["normalized_gc"]["avg_dep_dis"] == 1
    assert last["metadata"]["gc_score"] == pytest.approx(sum(last["metadata"]["normalized_gc"].values()) / 5)
    assert last["metadata"]["token_count"] == 1
    before = [(normalized / filename).read_bytes() for filename in shards]

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    options = ("--sample-only", "--score_path", str(normalized), "--sample_rate")
    run_cli(monkeypatch, annotated, sampling, *options, "1")
    sampled = sampling / "2_sampling/2_sample_result"
    with pytest.raises(ValueError, match="must be separate"):
        run_cli(monkeypatch, sampled, sampling, *options, "0.3")
    for filename in shards:
        assert (sampled / filename).read_bytes() == (annotated / filename).read_bytes()
    # A second budget reuses only the scores and must clear stale, now-empty output.
    run_cli(monkeypatch, annotated, sampling, *options, "0.01")
    assert all(not (sampled / filename).read_bytes() for filename in shards)
    assert [(normalized / filename).read_bytes() for filename in shards] == before
    assert not (sampling / "1_gc_data").exists()

    # The original combined command also keeps the full scored set for later sampling.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    combined = tmp_path / "combined"
    run_cli(monkeypatch, source, combined, "--tasks", "3", "--tokenizer_path", str(tokenizer), "--sample_rate", "1")
    for filename in shards:
        assert (combined / "annotated" / filename).read_bytes() == (annotated / filename).read_bytes()
        assert (combined / "2_sampling/2_sample_result" / filename).read_bytes() == (annotated / filename).read_bytes()


def test_reject_mismatched_shards_and_rows(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    normalized = tmp_path / "1_gc_data/6_normalized_gc"
    normalized.mkdir(parents=True)
    row = {"token_count": 1, "normalized_gc": {"pos_ent": 0}, "org_gc": {"pos_ent": 0.5}}
    (normalized / "00000.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matching annotated"):
        run_cli(monkeypatch, tmp_path, tmp_path, "--sample-only", "--sample_rate", "0.2")

    annotator = GcAnnotator(str(normalized), verify_scores=True)
    with pytest.raises(ValueError, match="mismatch"):
        list(annotator.run([Document(text="条目", id="1", metadata={**row, "token_count": 2})]))
    # Two single-document runs can have identical token counts and normalized scores.
    with pytest.raises(ValueError, match="mismatch"):
        list(annotator.run([Document(text="另一条", id="2", metadata={**row, "org_gc": {"pos_ent": 0.8}})]))
    with pytest.raises(ValueError):
        list(annotator.run([]))


def test_sample_rejects_stale_output_shards_before_writing(tmp_path, monkeypatch):
    annotated = tmp_path / "annotated"
    normalized = tmp_path / "1_gc_data/6_normalized_gc"
    results = tmp_path / "2_sampling/2_sample_result"
    for folder in (annotated, normalized, results):
        folder.mkdir(parents=True)
    (annotated / "00000.jsonl").touch()
    (normalized / "00000.jsonl").touch()
    previous = {"00000.jsonl": b'{"text":"first"}\n', "00001.jsonl": b'{"text":"second"}\n'}
    for name, content in previous.items():
        (results / name).write_bytes(content)
    with pytest.raises(ValueError, match="new output directory"):
        run_cli(monkeypatch, annotated, tmp_path, "--sample-only", "--sample_rate", "0.5")
    assert {path.name: path.read_bytes() for path in results.iterdir()} == previous
    assert not (tmp_path / "2_sampling/1_probability").exists()


@pytest.mark.parametrize("stage", ["1_gc_data/5_combined_gc", "1_gc_data/6_normalized_gc", "annotated"])
def test_score_rerun_rejects_stale_shards_before_scoring(tmp_path, monkeypatch, stage):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    output = tmp_path / "scores"
    folder = output / stage
    folder.mkdir(parents=True)
    for rank in range(3):
        (folder / f"{rank:05d}.jsonl").touch()
    with pytest.raises(ValueError, match="new output directory"):
        run_cli(
            monkeypatch, tmp_path, output, "--score-only", "--tasks", "1", "--rerun", "--tokenizer_path", "unused"
        )
    assert not (output / "logs").exists()
