"""WebUI pipeline boundaries, with no external model or GPU dependencies."""

import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webui"))
import task_manager as tm  # noqa: E402


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(tm, "TASKS_DIR", str(tmp_path / "tasks"))
    monkeypatch.setattr(tm, "RUNS", {})
    task = tm.Task()
    task.init()
    return task


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_rows(folder):
    return [
        json.loads(line)
        for path in sorted(Path(folder).glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


@pytest.fixture
def scored(task):
    # Existing one-click tasks may have a sampled or even empty final output.
    task.save_config({"steps": ["fcd"], "workers": 1, "sample": tm.sampling_params("fcd", "hard", 0.01)})
    root = Path(task.work_dir) / "fcd"
    (root / "fcd_score").mkdir(parents=True)
    for rank, (filename, scores) in enumerate([("B.jsonl", [0.1, 0.9]), ("a.jsonl", [0.8, 0.6, 0.3])]):
        rows = [
            {"id": i, "text": f"{rank}-{i}", "metadata": {"fcd_score": score, "rank": "shared"}}
            for i, score in enumerate(scores)
        ]
        write_rows(root / "annotated" / filename, rows)
        (root / "fcd_score" / f"{rank:05d}.json").write_text(json.dumps(scores), encoding="utf-8")
    task.set_status("completed")
    return task


def test_config_replacement_keeps_last_complete_file_on_failure(scored):
    previous = scored.load_config()
    with pytest.raises(TypeError):
        scored.save_config({"steps": ["sample"], "invalid": object()})
    assert scored.load_config() == previous
    assert not list(Path(scored.task_dir).glob("*.tmp"))


def test_task_listing_and_deletion_ignore_unrelated_paths(task, monkeypatch):
    root = Path(tm.TASKS_DIR)
    for name in (".ipynb_checkpoints", "backup", "task_", "task_1.old"):
        (root / name).mkdir()
    (root / "task_2").touch()
    assert [item["task_id"] for item in tm.list_tasks()] == [task.task_id]
    with monkeypatch.context() as context:
        context.setattr(tm.shutil, "rmtree", lambda *args, **kwargs: pytest.fail("unexpected deletion"))
        for invalid in (None, "", ".", "..", "backup", "task_", "task_1.old", "task_1/input"):
            with pytest.raises(ValueError, match="任务编号"):
                tm.delete_task(invalid)
        assert not tm.delete_task("task_2")
        assert not tm.delete_task("task_3")
    assert tm.delete_task(task.task_id)
    assert not tm.delete_task(task.task_id)
    assert (root / "backup").is_dir()


def test_delete_rejects_redirected_task_directory(task, monkeypatch):
    # Simulate a junction on systems where creating links requires elevated privileges.
    task_path = Path(task.task_dir).resolve()
    resolve = Path.resolve
    with monkeypatch.context() as context:
        context.setattr(Path, "resolve", lambda path: task_path.parent if path == task_path else resolve(path))
        context.setattr(tm.shutil, "rmtree", lambda *args, **kwargs: pytest.fail("unexpected deletion"))
        assert not tm.list_tasks()
        with pytest.raises(ValueError, match="任务目录"):
            tm.delete_task(task.task_id)


def test_delete_rechecks_run_and_status(task, monkeypatch):
    for state in ("running", "stopping"):
        task.set_status(state)
        with pytest.raises(ValueError, match="停止任务"):
            tm.delete_task(task.task_id)
    task.set_status("completed")
    monkeypatch.setitem(tm.RUNS, task.task_id, {})
    with pytest.raises(ValueError, match="停止任务"):
        tm.delete_task(task.task_id)
    assert task.get_status()["status"] == "completed"


def test_new_fcd_scores_supersede_old_top_level_values_during_sampling(task, monkeypatch):
    rows = [
        {"text": "first", "fcd_score": 99, "metadata": {"source": "old", "fcd_score": 42}},
        {"text": "second"},
    ]
    write_rows(Path(task.input_dir) / "raw.jsonl", rows)
    task.save_config({"steps": ["fcd"]})
    root = Path(task.work_dir) / "fcd"
    (root / "fcd_score").mkdir(parents=True)
    (root / "fcd_score/00000.json").write_text("[0.9, 0.1]", encoding="utf-8")
    with monkeypatch.context() as context:
        context.setattr(tm, "run_script", lambda *args: 0)
        assert tm.step_calc_fcd(task, {}, task.input_dir)[0]
    task.set_status("completed")
    annotated = read_rows(root / "annotated")
    assert annotated[0]["fcd_score"] == annotated[0]["metadata"]["fcd_score"] == 0.9
    assert "fcd_score" not in annotated[1]
    assert read_rows(task.input_dir) == rows
    sample = tm.create_sampling_task(task, "hard", 0.5)
    tm.run_pipeline(sample, sample.load_config(), workers=1)
    assert sample.get_status()["status"] == "completed", sample.get_log()
    selected, = read_rows(sample.output_dir)
    assert selected["metadata"]["source"] == "old"
    assert selected["metadata"]["fcd_score"] == 0.9


def test_sample_runs_on_original_shards_after_parent_deletion(scored, monkeypatch):
    monkeypatch.setattr(tm, "MAX_ROWS_PER_FILE", 2)
    assert tm.sampling_source(scored) == "fcd"
    sample = tm.create_sampling_task(scored, "hard", 0.5)
    second = tm.create_sampling_task(scored, "cdf", 0.2)
    assert sample.task_id != second.task_id
    assert scored.load_config()["sample"]["sample_rate"] == 0.01
    assert scored.get_status()["status"] == "completed"
    assert tm.load_scores(second) == tm.load_scores(sample) == tm.load_scores(scored)
    assert tm.delete_task(scored.task_id)
    assert sample.count_input_rows() == second.count_input_rows() == 5
    config = sample.load_config()
    assert config["source_task"] == scored.task_id
    assert config["steps"] == ["sample"]
    assert config["workers"] == 1
    tm.run_pipeline(sample, config, workers=2)
    assert sample.get_status()["status"] == "completed", sample.get_log()
    rows = read_rows(sample.output_dir)
    assert [(row["text"], row["metadata"]["fcd_score"]) for row in rows] == [("0-1", 0.9), ("1-0", 0.8)]
    assert all(row["metadata"]["rank"] == "shared" for row in rows)
    assert [row["id"] for row in rows] == [1, 0]
    assert "calc_fcd.py" not in sample.get_log() and "split.py" not in sample.get_log()
    config["sample"] = tm.sampling_params("fcd", "random", 1)
    tm.run_pipeline(sample, config, workers=1)
    assert sample.get_status()["status"] == "completed", sample.get_log()
    assert len(read_rows(sample.output_dir)) == 5
    assert tm.load_scores(sample) == [0.1, 0.9, 0.8, 0.6, 0.3]


def test_invalid_or_incomplete_snapshots_leave_no_task(scored, monkeypatch):
    for method, rate in [("hard", 0), ("cdf", 1.1), ("hard", float("nan")), ("invalid", 0.5)]:
        with pytest.raises(ValueError):
            tm.create_sampling_task(scored, method, rate)
    scored.set_status("stopped")
    assert not tm.sampling_source(scored)
    scored.set_status("completed")
    with monkeypatch.context() as context:
        context.setitem(tm.RUNS, "task_99", {})
        with pytest.raises(ValueError, match="正在运行"):
            tm.create_sampling_task(scored, "hard", 0.5)
    scores = Path(scored.work_dir) / "fcd/fcd_score/00001.json"
    scores.write_text("[0.8, NaN, 0.3]", encoding="utf-8")
    with pytest.raises(ValueError, match="无效"):
        tm.create_sampling_task(scored, "hard", 0.5)
    scores.write_text("[0.8]", encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        tm.create_sampling_task(scored, "hard", 0.5)
    scores.write_text("[0.6, 0.8, 0.3]", encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        tm.create_sampling_task(scored, "hard", 0.5)
    scores.unlink()
    assert not tm.sampling_source(scored)
    with pytest.raises(ValueError):
        tm.create_sampling_task(scored, "hard", 0.5)
    assert [item["task_id"] for item in tm.list_tasks()] == [scored.task_id]


def test_gc_sample_uses_normalized_scores_without_models(task, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    root = Path(task.work_dir) / "cdf_gc"
    keys = ("pos_ent", "con_ent", "dep_ent", "avg_dep_height", "avg_dep_dis")
    scores = [
        {"token_count": 12, "org_gc": dict.fromkeys(keys, n), "normalized_gc": dict.fromkeys(keys, n / 10)}
        for n in (4, 8)
    ]
    rows = [{"text": f"测试{i}", "metadata": score} for i, score in enumerate(scores)]
    write_rows(root / "annotated/00000.jsonl", rows)
    write_rows(root / "1_gc_data/6_normalized_gc/00000.jsonl", scores)
    task.save_config({"steps": ["cdf_gc"], "gc_params": {"score_only": True}})
    task.set_status("completed")
    assert tm.sampling_source(task) == "cdf_gc"
    hard = tm.create_sampling_task(task, "hard", 0.5, unit="doc", direction="low")
    tm.run_pipeline(hard, hard.load_config(), workers=1)
    assert [row["text"] for row in read_rows(hard.output_dir)] == ["测试0"]
    sample = tm.create_sampling_task(task, "cdf", 1)
    assert sample.load_config()["sample"]["unit"] == "token"
    assert tm.load_scores(sample, "gc:pos_ent") == [0.4, 0.8]
    assert tm.load_scores(sample, "gc:score") == pytest.approx([0.4, 0.8])
    tm.run_pipeline(sample, sample.load_config(), workers=1)
    assert sample.get_status()["status"] == "completed", sample.get_log()
    assert "cdf_sample.py" in sample.get_log() and "calc_gc.py" not in sample.get_log()
    output = read_rows(sample.output_dir)
    assert [row["text"] for row in output] == ["测试0", "测试1"]
    assert [row["metadata"]["normalized_gc"] for row in output] == [score["normalized_gc"] for score in scores]


def test_legacy_gc_distribution_requires_all_components_for_total_only(task):
    path = Path(task.work_dir) / "cdf_gc/1_gc_data/6_normalized_gc/00000.jsonl"
    write_rows(path, [
        {"normalized_gc": {"pos_ent": 0.25}},
        {"normalized_gc": {"pos_ent": 1, "dep_ent": 0.5, "con_ent": 0, "avg_dep_height": 0, "avg_dep_dis": 0}},
    ])
    assert tm.load_scores(task, "gc:pos_ent") == [0.25, 1]
    assert tm.load_scores(task, "gc:score") == pytest.approx([0.3])


@pytest.mark.parametrize("score_only", [True, False])
def test_gc_scoring_commands(task, monkeypatch, score_only):
    commands = []
    monkeypatch.setattr(tm, "run_script", lambda cmd, *args, **kwargs: commands.append(cmd) or 0)
    config = {"gc_params": {"score_only": score_only, "sample_rate": 0.25}}
    ok, result = tm.step_calc_cdf_gc(task, config, task.input_dir)
    assert ok and len(commands) == 1
    assert ("--score-only" in commands[0]) == score_only
    assert ("--sample_rate" in commands[0]) != score_only
    assert Path(result).name == ("annotated" if score_only else "2_sample_result")


def test_clean_switches_forwarded_and_only_final_groups_merged(task, monkeypatch):
    def run(cmd, log):
        assert "--languages" not in cmd
        assert {arg for arg in cmd if arg.startswith("--no-")} == {
            "--no-language-filter", "--no-language-match", "--no-language-score",
            "--no-quality-filter", "--no-gopher-repetition", "--no-gopher-quality", "--no-fineweb-quality",
            "--no-minhash", "--no-pii",
        }
        root = Path(cmd[cmd.index("--output_path") + 1]) / "3_minhash_deduplication"
        for group in ("zh", "other"):
            write_rows(root / group / "4_result/output/00000.jsonl", [{"text": group}])
            write_rows(root / group / "4_result/removed/00000.jsonl", [{"text": "removed"}])
        return 0

    monkeypatch.setattr(tm, "run_script", run)
    ok, result = tm.step_data_clean(task, {"languages": [], "clean_rules": dict.fromkeys(tm.CLEAN_RULES, False)})
    assert ok
    assert read_rows(result) == [{"text": "other"}, {"text": "zh"}]
    with pytest.raises(ValueError, match="保留语言"):
        tm.step_data_clean(task, {"languages": []})
