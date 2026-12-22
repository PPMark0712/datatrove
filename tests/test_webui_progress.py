"""Progress reflects actual DataTrove rank markers, including during cancellation."""

import json
import os
import sys
import threading
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webui"))
import task_manager as tm  # noqa: E402
import task_progress as progress  # noqa: E402


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(tm, "TASKS_DIR", str(tmp_path / "tasks"))
    monkeypatch.setattr(tm, "RUNS", {})
    task = tm.Task()
    task.init()
    task.save_config({"steps": ["data_clean", "fcd"], "sample": {"method": "random", "score_source": "fcd"}})
    return task


def executor(folder, total=4, done=1, **options):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "executor.json").write_text(json.dumps({"tasks": total, **options}), encoding="utf-8")
    if done:
        ranks = folder / "completions"
        ranks.mkdir()
        for rank in range(done):
            (ranks / f"{rank:05d}").touch()
    return folder


def test_only_active_executor_counts_valid_ranks_and_reuses_unchanged_counts(task, monkeypatch):
    task.set_status("running", "data_clean")
    logs = Path(task.work_dir) / "data_clean/logs"
    folder = executor(logs / "1_language_filter", done=2)
    markers = folder / "completions"
    for name in ("00004", "0002", "00002.tmp", "other"):
        (markers / name).touch()
    (markers / "00003").mkdir()
    os.utime(markers, (100, 100))
    executor(Path(task.work_dir) / "fcd/logs/calc_fcd", total=20)
    calls = []
    count = progress._count_ranks

    def record(path, *args, **kwargs):
        calls.append(path)
        return count(path, *args, **kwargs)

    monkeypatch.setattr(progress, "_count_ranks", record)
    expected = {"step": "data_clean", "stage": "语言过滤", "index": 1, "count": 3, "done": 2, "total": 4}
    assert task.get_progress() == expected
    assert tm.Task(task.task_id).get_progress(task.get_status()) == expected
    assert calls == [markers]
    (markers / "00002").touch()
    assert task.get_progress() == {**expected, "done": 3}
    assert calls == [markers, markers]

    executor(logs / "2_quality_filter/en")
    assert task.get_progress()["stage"] == "质量筛选 · 英文"
    executor(logs / "3_minhash_deduplication/en/2_buckets", total=14, done=6)
    current = task.get_progress()
    assert (current["total"], current["done"], current["index"]) == (14, 6, 1)
    assert "MinHash" in current["stage"]
    executor(logs / "2_quality_filter/zh")
    assert task.get_progress()["stage"] == "质量筛选 · 中文"


def test_fcd_and_sampling_stages_change_independently(task):
    task.set_status("running", "calc_fcd")
    work = Path(task.work_dir)
    executor(work / "fcd/logs/calc_fcd", done=0)
    assert task.get_progress() == {
        "step": "calc_fcd", "stage": "计算词汇难度", "index": 2, "count": 3, "done": 0, "total": 4,
    }
    task.set_status("running", "sample")
    executor(work / "sample/logs/counter")
    assert task.get_progress()["stage"] == "统计文档数"
    executor(work / "sample/logs", done=2)
    assert task.get_progress() == {
        "step": "sample", "stage": "随机采样", "index": 3, "count": 3, "done": 2, "total": 4,
    }


def test_gc_combined_and_score_only_plans(task):
    task.set_status("running", "calc_cdf_gc")
    task.save_config({"steps": ["data_clean", "cdf_gc"]})
    logs = Path(task.work_dir) / "cdf_gc/logs"
    executor(logs / "gc/dependency_parsing", done=3)
    assert task.get_progress() == {
        "step": "calc_cdf_gc", "stage": "依存句法分析", "index": 2, "count": 3, "done": 3, "total": 4,
    }
    executor(logs / "sampling/probability_calculator", total=1, done=0)
    assert task.get_progress() == {
        "step": "sample", "stage": "计算采样概率", "index": 3, "count": 3, "done": 0, "total": 1,
    }
    task.save_config({"steps": ["cdf_gc"], "gc_params": {"score_only": True}})
    current = task.get_progress()
    assert (current["step"], current["index"], current["count"]) == ("calc_cdf_gc", 1, 1)


def test_gc_sample_resume_counts_rewritten_markers_only(task):
    task.set_status("running", "sample")
    task.save_config({"steps": ["sample"], "sample": {"score_source": "cdf_gc"}, "rerun": False})
    folder = executor(Path(task.work_dir) / "sample/logs/sampling/sample_result", done=2, skip_completed=False)
    old = folder / "completions/00000"
    os.utime(old, (100, 100))
    assert task.get_progress() == {
        "step": "sample", "stage": "按 token 预算采样", "index": 1, "count": 1, "done": 1, "total": 4,
    }
    old.touch()
    assert task.get_progress()["done"] == 2


def test_empty_partial_and_old_logs_never_imply_completed_work(task):
    task.set_status("running", "split")
    assert task.get_progress()["total"] == 0
    executor(Path(task.split_dir) / "logs", total=8)
    assert task.get_progress()["total"] == 8
    task.set_status("running", "data_clean")
    folder = executor(Path(task.work_dir) / "data_clean/logs/3_minhash_deduplication/all/4_filter")
    task.save_config({"steps": ["data_clean"], "clean_rules": {"minhash": False, "pii": False}})
    assert task.get_progress()["stage"] == "写入清洗结果"
    task.set_status("running", "merge_output")
    assert task.get_progress()["total"] == 0
    task.set_status("completed")
    assert task.get_progress()["total"] == 0
    task.set_status("running")  # A rerun has not cleared the old work tree yet.
    assert task.get_progress()["total"] == 0
    task.set_status("running", "data_clean")
    (folder / "executor.json").write_text('{"tasks":', encoding="utf-8")
    assert task.get_progress()["total"] == 0


def test_stop_preserves_active_stage_and_ignores_stale_clicks(task):
    executor(Path(task.work_dir) / "fcd/logs/calc_fcd")
    task.set_status("running", "calc_fcd")
    run = tm.RUNS[task.task_id] = {"cancel": threading.Event(), "proc": None}
    running = task.get_progress()
    task.stop()
    assert task.get_status()["status"] == "stopping" and run["cancel"].is_set()
    assert task.get_progress() == running
    with pytest.raises(tm.PipelineStopped):
        task.set_status("completed")
    task.set_status("stopped")
    assert task.get_progress() == running
    run["cancel"].clear()
    task.set_status("completed")
    final = task.get_status()
    task.stop()
    assert not run["cancel"].is_set() and task.get_status() == final
