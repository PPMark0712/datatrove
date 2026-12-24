"""Composition, form choices and the unit used for result reporting."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webui"))
import app
import handlers
import task_manager as tm
import workbench_form as form
from record_stats import RecordStats, folder_stats
from sampling import gpu_devices, gpu_selection, source_stats


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(tm, "TASKS_DIR", str(tmp_path / "tasks"))
    monkeypatch.setattr(tm, "RUNS", {})
    job = tm.Task()
    job.init()
    return job


def write_input(task, data):
    path = Path(task.input_dir) / "input.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for i, meta in enumerate(data):
            stream.write(json.dumps({"text": f"doc {i}", "metadata": meta}) + "\n")


def test_input_capabilities_require_every_record(task):
    write_input(task, [
        {"token_count": 1, "fcd_score": 0.4, "gc_score": 0.1},
        {"token_count": True, "fcd_score": 0.2},
    ])
    stats = folder_stats(task.input_dir)
    assert stats == RecordStats(2, None, ("fcd",))
    fields = form.config_fields({})
    fields.update(clean=False, sample=True, method="hard", sample_source="fcd", unit="token")
    with pytest.raises(ValueError, match="Token"):
        form.make_config(*fields.values(), stats=stats)
    controls = form.sampling_updates(fields, stats)
    assert controls["unit"]["value"] == "doc" and not controls["unit"]["interactive"]
    assert controls["sample_source"]["value"] == "fcd"
    fields.update(score="cdf_gc", count_tokens=True)
    controls = form.sampling_updates(fields, stats)
    assert {key for _, key in controls["sample_source"]["choices"]} == {"fcd", "cdf_gc"}
    assert controls["unit"]["value"] == "token"


def test_random_without_scores_and_independent_recount(task, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    write_input(task, [{} for _ in range(5)])
    fields = form.config_fields({})
    fields.update(clean=False, sample=True, method="random", sample_rate=0.6, workers=1)
    config = form.make_config(*fields.values())
    assert config["steps"] == ["sample"]
    tm.run_pipeline(task, config, workers=1)
    assert task.get_status()["status"] == "completed", task.get_log()
    assert folder_stats(task.output_dir) == RecordStats(3)
    assert "未计算" in handlers.result_view(task)[0]
    with pytest.raises(ValueError, match="Token"):
        tm.create_sampling_task(task, "random", 0.5, unit="token")
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = str(tmp_path / "tokenizer.json")
    tokenizer.save(path)
    child = tm.create_sampling_task(task, "random", 0.5, unit="token", count_tokens=True, tokenizer_path=path)
    assert child.count_input_rows() == 5
    assert child.load_config()["steps"] == ["count_tokens", "sample"]
    tm.run_pipeline(child, child.load_config(), workers=1)
    assert child.get_status()["status"] == "completed", child.get_log()
    assert folder_stats(child.output_dir) == RecordStats(2, 4)
    summary = handlers.result_view(child)[0]
    assert "文档 5 → 2" in summary and "Token 10 → 4" in summary and "40.0%" in summary
    assert not source_stats(child).scores


@pytest.mark.parametrize("kind,expected", [("fcd", "doc 0"), ("cdf_gc", "doc 1")])
def test_select_inline_score_without_rescoring(task, kind, expected):
    write_input(task, [
        {"fcd_score": 0.8, "gc_score": 0.1, "token_count": 7},
        {"fcd_score": 0.4, "gc_score": 0.9, "token_count": 3},
    ])
    stats = folder_stats(task.input_dir)
    fields = form.config_fields({})
    fields.update(clean=False, sample=True, method="hard", sample_source=kind, sample_rate=0.5, workers=1)
    config = form.make_config(*fields.values(), stats=stats)
    assert config["steps"] == ["sample"] and config["sample"]["unit"] == "doc"
    tm.run_pipeline(task, config, workers=1)
    assert task.get_status()["status"] == "completed", task.get_log()
    assert json.loads((Path(task.output_dir) / "00000.jsonl").read_text(encoding="utf-8"))["text"] == expected
    assert tm.load_scores(task, "gc:score") == [0.1, 0.9]
    assert tm.load_scores(task, "fcd") == [0.8, 0.4]
    assert "calc_gc.py" not in task.get_log() and "calc_fcd.py" not in task.get_log()


def test_gpu_deployment_bounds_backend_and_command(task, monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    monkeypatch.setenv("WEBUI_CUDA", "7,3,4")
    assert gpu_devices() == ("7", "4")
    assert gpu_selection(1) == "7"
    for count in (0, 3, 1.3, None, True):
        with pytest.raises(ValueError, match="GPU"):
            gpu_selection(count)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)))
    fields = form.config_fields({})
    fields.update(clean=False, score="cdf_gc", gpu_count=2, ltp=str(tmp_path), sample=True,
                  sample_source="cdf_gc", unit="token", method="hard_cdf", direction="low", hard_ratio=0.3)
    write_input(task, [{"token_count": 18}])
    config = form.make_config(*fields.values(), stats=folder_stats(task.input_dir))
    assert config["steps"] == ["cdf_gc", "sample"]
    assert config["sample"]["direction"] == "low" and config["sample"]["hard_ratio"] == 0.3
    calls = []
    monkeypatch.setattr(tm, "run_script", lambda cmd, log, env: calls.append((cmd, env)) or 0)
    assert tm.step_calc_cdf_gc(task, config, task.input_dir)[0]
    cmd, env = calls[0]
    assert env["CUDA_VISIBLE_DEVICES"] == "7,4"
    assert cmd[cmd.index("--gpu_count") + 1] == "2"
    assert "--reuse_tokens" in cmd and "--tokenizer_path" not in cmd
    monkeypatch.setenv("WEBUI_CUDA", "4")
    with pytest.raises(ValueError, match="GPU"):
        tm.step_calc_cdf_gc(task, config, task.input_dir)
    assert len(calls) == 1


def test_workbench_uses_numeric_rates_and_inline_task_rename(task):
    ui = app.build_app()
    components = list(ui.blocks.values())
    assert not any(getattr(c, "label", None) == "任务管理" for c in components)
    assert any(getattr(c, "elem_id", None) == "edit-task" for c in components)
    rates = [c for c in components if (getattr(c, "label", "") or "").startswith("采样率")]
    assert len(rates) == 2 and all(isinstance(c, app.gr.Number) for c in rates)
    assert any(getattr(c, "elem_id", None) == "sample-task" for c in components)
