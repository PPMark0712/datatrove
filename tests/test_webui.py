"""Regression checks for WebUI controls, cached statistics and process cancellation."""

import builtins
import os
import sys
import time
from pathlib import Path

import pytest


pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webui"))
import task_manager as tm
import handlers
import record_stats
import app as webapp


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(tm, "TASKS_DIR", str(tmp_path / "tasks"))
    monkeypatch.setattr(tm, "WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(webapp, "WORKSPACE_DIR", tm.WORKSPACE_DIR)
    Path(tm.TASKS_DIR).mkdir()
    Path(tm.WORKSPACE_DIR).mkdir()
    record_stats._inspect.cache_clear()
    task = tm.Task()
    task.init()
    yield task
    tm.RUNS.clear()
    record_stats._inspect.cache_clear()


@pytest.mark.parametrize("score", [0.0, 0.45, 1.0])
def test_constant_scores_show_the_actual_value_and_cdf_jump(score):
    fig = tm.plot_score_distribution([score] * 3)
    import matplotlib.pyplot as plt

    try:
        mass, cdf = fig.axes
        assert mass.get_xlim() == cdf.get_xlim() == (0, 1)
        assert list(mass.lines[0].get_xdata()) == [score]
        assert list(cdf.lines[0].get_xdata()) == [0, score, score, 1]
        assert list(cdf.lines[0].get_ydata()) == [0, 0, 1, 1]
    finally:
        plt.close(fig)


def test_narrow_score_axes_show_absolute_values():
    import numpy as np

    scores = [0.5432101, 0.5432102]
    fig = tm.plot_score_distribution(scores)
    import matplotlib.pyplot as plt

    try:
        fig.canvas.draw()
        edges = np.linspace(*scores, 101)
        pdf, cdf = fig.axes
        np.testing.assert_allclose(pdf.lines[0].get_xdata(), (edges[:-1] + edges[1:]) / 2, rtol=0, atol=1e-15)
        np.testing.assert_allclose(cdf.lines[0].get_xdata(), edges, rtol=0, atol=1e-15)
        for ax in fig.axes:
            assert not ax.xaxis.get_offset_text().get_text()
            assert all(t.get_text().startswith("0.54321") for t in ax.get_xticklabels())
    finally:
        plt.close(fig)


def test_sampling_can_be_disabled_after_fcd_is_disabled():
    values = handlers.config_values()
    values[12] = True
    assert handlers.config_controls(values)[12]["interactive"]
    assert not handlers.config_controls(values)[13]["interactive"]
    assert not handlers.config_controls(values, busy=True)[12]["interactive"]
    values[12] = False
    assert handlers.make_config(*values)["steps"] == ["data_clean"]


@pytest.mark.parametrize("workers", [None, 0, -1, 1.5, 33])
def test_worker_count_requires_a_bounded_integer_for_all_runs(workers):
    from workbench_form import config_fields

    sample = {"steps": ["sample"], "sample": tm.sampling_params("fcd", "hard", 0.5)}
    for previous in ({}, sample):
        fields = config_fields(previous)
        fields["workers"] = workers
        with pytest.raises(webapp.gr.Error, match="最大工作进程数"):
            handlers.make_config(*fields.values(), previous=previous)


def test_worker_field_and_live_task_progress(task):
    task.save_config({"steps": ["data_clean", "fcd"], "workers": 32})
    task.set_status("running", "calc_fcd")
    state = task.get_status()
    ui = webapp.build_app()
    callbacks = {fn.fn.__name__: fn for fn in ui.fns.values() if fn.fn}
    render = callbacks["render"]
    rendered = render.fn("", task.task_id, "task", {})
    controls = dict(zip(render.outputs, rendered, strict=True))
    number = next(c for c in controls if getattr(c, "elem_id", None) == "worker-count")
    arrows = [c for c in controls if "worker-arrow" in (getattr(c, "elem_classes", None) or [])]
    assert isinstance(number, webapp.gr.Number)
    assert (number.minimum, number.maximum, number.step) == (1, 32, 1)
    assert controls[number]["value"] == 32
    assert len(arrows) == 2 and all(not controls[c]["interactive"] for c in [number, *arrows])
    header = next(c for c in controls if getattr(c, "elem_id", None) == "task-status")
    assert "第 4 / 4 阶段 · FCD 评分" in controls[header]
    assert "<progress" in controls[header] and "value=" not in controls[header]

    folder = Path(task.work_dir) / "fcd/logs/calc_fcd"
    (folder / "completions").mkdir(parents=True)
    (folder / "executor.json").write_text('{"tasks": 3}', encoding="utf-8")
    (folder / "completions/00001").touch()
    Path(task.log_file).write_text("Scoring documents", encoding="utf-8")
    poll = callbacks["poll"]
    updates = dict(zip(poll.outputs, poll.fn(task.task_id, state, {}), strict=True))
    assert 'max="3" value="1"' in updates[header]
    assert "已完成 1 / 3 个子任务" in updates[header]
    assert "Scoring documents" in updates.values()
    assert updates[number] == webapp.gr.skip()
    task.set_status("completed")
    assert "<progress" not in handlers.status_html(task)


def test_resume_restores_saved_config_and_preserves_other_drafts(task, monkeypatch):
    task.save_config({"steps": ["data_clean"], "workers": 4})
    task.set_status("stopped")
    draft = handlers.config_values(task)
    draft[-1] = 16
    drafts = {task.task_id: draft, "task_2": draft}
    launches = []
    monkeypatch.setattr(webapp, "run_pipeline_async", lambda *args: launches.append(args))
    ui = webapp.build_app()
    callbacks = {fn.fn.__name__: fn for fn in ui.fns.values() if fn.fn}
    restored = callbacks["resume_task"].fn(task.task_id, drafts)
    assert restored == {"task_2": draft}
    assert drafts[task.task_id][-1] == 16  # Do not mutate the input State.
    assert launches[0][1]["rerun"] is False
    assert launches[0][2] == 4
    render = callbacks["render"]
    rendered = render.fn("", task.task_id, "task", restored)
    controls = dict(zip((component._id for component in render.outputs), rendered))
    workers = next(component for component in render.outputs
                   if getattr(component, "label", None) == "最大工作进程数")
    assert controls[workers._id]["value"] == 4

    def reject(*args):
        raise ValueError("busy")

    monkeypatch.setattr(webapp, "run_pipeline_async", reject)
    with pytest.raises(Exception, match="busy"):
        callbacks["resume_task"].fn(task.task_id, drafts)
    assert drafts[task.task_id][-1] == 16


def test_result_refresh_reuses_counts_and_invalidates_changed_files(task, monkeypatch):
    source = Path(task.input_dir) / "input.jsonl"
    output = Path(task.output_dir) / "output.jsonl"
    source.write_text('{"text":"a"}\n\n{"text":"b"}\n', encoding="utf-8")
    output.write_text('{"text":"a"}\n', encoding="utf-8")
    task.save_config({"steps": []})
    task.set_status("completed")
    opened = []
    original_open = builtins.open

    def count_open(path, *args, **kwargs):
        if str(path).endswith(".jsonl"):
            opened.append(str(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", count_open)
    assert handlers.result_view(task)[1] == [["输入", 2], ["最终输出", 1]]
    first_reads = len(opened)
    assert first_reads == 2
    assert tm.Task(task.task_id).count_input_rows() == 2
    assert handlers.result_view(tm.Task(task.task_id))[2] == 1
    assert len(opened) == first_reads
    with original_open(output, "a", encoding="utf-8") as stream:
        stream.write('{"text":"b"}\n')
    assert handlers.result_view(task)[2] == 2
    assert len(opened) == first_reads + 1
    output.unlink()
    assert handlers.result_view(task)[2] == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows process tree regression")
def test_stop_terminates_real_worker_and_child(task, tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")

    pid_file = tmp_path / "child.pid"
    child_code = "import time; time.sleep(120)"
    parent_code = (
        "import subprocess,sys,time; from pathlib import Path; "
        f"child=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
        f"Path({str(pid_file)!r}).write_text(str(child.pid)); time.sleep(120)"
    )

    def split(task, workers):
        tm.run_script([sys.executable, "-c", parent_code], task.log_file)
        return True

    monkeypatch.setattr(tm, "step_split", split)
    thread = tm.run_pipeline_async(task, {"steps": [], "rerun": True}, workers=1)
    process = None
    child = None
    try:
        deadline = time.monotonic() + 10
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), task.get_log()
        child = psutil.Process(int(pid_file.read_text()))
        process = tm.RUNS[task.task_id]["proc"]
        task.stop()
        thread.join(10)
        assert not thread.is_alive()
        assert task.get_status()["status"] == "stopped"
        assert process.poll() is not None
        assert not child.is_running()
        assert task.task_id not in tm.RUNS
    finally:
        if process and process.poll() is None:
            tm.terminate_process_tree(process, force=True)
        if child and child.is_running():
            child.kill()
        thread.join(10)

def test_rerun_requires_explicit_confirmation(task, monkeypatch):
    task.save_config({'steps': ['data_clean']})
    task.set_status('completed')
    launches = []
    monkeypatch.setattr(webapp, 'run_pipeline_async', lambda *args: launches.append(args))
    ui = webapp.build_app()
    callbacks = {fn.fn.__name__: fn for fn in ui.fns.values() if fn.fn}
    start = callbacks['start_task'].fn
    with pytest.raises(Exception, match='确认替换旧结果'):
        start(task.task_id, False, *handlers.config_values(task))
    assert not launches
    start(task.task_id, True, *handlers.config_values(task))
    assert len(launches) == 1
    render = callbacks['render']
    rendered = render.fn('', task.task_id, 'task', {})
    assert len(rendered) == len(render.outputs)
    acknowledgment = next(value for component, value in zip(render.outputs, rendered)
                          if getattr(component, 'label', '') == '我确认重新运行，替换此任务的旧结果')
    assert acknowledgment['value'] is False
    assert acknowledgment['visible'] is True
    poll = callbacks['poll']
    polled = poll.fn(task.task_id, {'status': 'running'}, {})
    assert len(polled) == len(poll.outputs)
    task.set_status('created')
    start(task.task_id, False, *handlers.config_values(task))
    assert len(launches) == 2

def test_create_task_uses_visible_dataset(task):
    dataset = Path(tm.WORKSPACE_DIR) / "sample"
    dataset.mkdir()
    (dataset / "input.jsonl").write_text('{"text":"sample"}\n', encoding="utf-8")
    ui = webapp.build_app()
    create = next(fn.fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "new_task")
    previous = set(Path(tm.TASKS_DIR).iterdir())
    with pytest.raises(Exception, match="请先选择"):
        create(dataset.name, "task")
    assert set(Path(tm.TASKS_DIR).iterdir()) == previous
    _, tid, mode = create(dataset.name, "dataset")
    assert mode == "task"
    assert tm.Task(tid).count_input_rows() == 1


def test_cleaning_audit_reads_exclusions_and_preserves_metadata(task):
    import json
    from cleaning_audit import exclusion_source
    from preview import new_preview, load_page, read_detail

    root = Path(task.work_dir) / "data_clean"
    paths = {
        "language": root / "1_language_filter/removed/1_other_languages/00000.jsonl",
        "quality": root / "2_quality_filter/en/removed/2_gopher_quality_filter/gopher_short_doc/00000.jsonl",
        "dedup": root / "3_minhash_deduplication/en/4_result/removed/00000.jsonl",
    }
    for stage, path in paths.items():
        path.parent.mkdir(parents=True)
        metadata = {"language": "en", "language_score": 0.5, "nested": {"key": "值"}}
        if stage == "quality":
            metadata["filter_reason"] = "gopher_short_doc"
        row = {"id": stage, "text": "原始正文" * 100, "metadata": metadata}
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        original = path.read_bytes()
        state = load_page(new_preview(exclusion_source(task.work_dir, stage)))
        assert len(state["rows"]) == 1
        assert len(state["rows"][0]) == 4
        text, detail = read_detail(state, 0)
        details = json.loads(detail)
        assert row["text"] in text
        assert details["nested"] == metadata["nested"]
        assert details["filter_reason"]
        assert details["filter_reason_description"] == state["rows"][0][2]
        assert ("filter_reason_source" in details) == (stage != "quality")
        assert path.read_bytes() == original
    assert load_page(new_preview(exclusion_source(task.work_dir, "dedup")))["rows"][0][2] == "MinHash 判定为重复文档"
    # Passing records and sampled-out records must never appear in the audit.
    other = root / "final/output.jsonl"
    other.parent.mkdir()
    other.write_text('{"text":"kept"}\n', encoding="utf-8")
    assert len(exclusion_source(task.work_dir, "language")["files"]) == 1


def test_cleaning_audit_empty_output_and_stage_reset(task):
    task.save_config({"steps": ["data_clean", "fcd"]})
    task.set_status("completed")
    assert not handlers.has_scores(handlers.result_view(task)[1])
    ui = webapp.build_app()
    render = next(fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "render")
    values = render.fn("", task.task_id, "task", {})
    assert len(values) == len(render.outputs)
    audit = next(i for i, component in enumerate(render.outputs)
                 if getattr(component, "elem_id", None) == "audit-preview")
    assert values[audit]["open"] is False
    # Even when the final output is empty, exclusions remain accessible.
    assert values[audit - 2]["visible"] is True
    assert values[audit - 1]["value"] == "language"
    switch = next(fn.fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "switch_audit_stage")
    page = switch(task.task_id, "quality")
    assert page[0]["open"] and not page[1]["rows"]


def test_audit_filters_paging_and_detail_are_page_local(task, monkeypatch):
    import json
    import audit_preview
    from preview import read_detail

    task.save_config({"steps": ["data_clean"]})
    task.set_status("completed")
    path = Path(task.work_dir) / "data_clean/2_quality_filter/zh/removed/mixed.jsonl"
    path.parent.mkdir(parents=True)
    reasons = ["dup_line_frac"] * 120 + ["gopher_short_doc"] * 22 + ["short_line_ratio"] * 3
    with path.open("w", encoding="utf-8") as f:
        for i, reason in enumerate(reasons):
            row = {"text": f"record {i} " + "内容" * 200, "metadata": {"filter_reason": reason}}
            print(json.dumps(row, ensure_ascii=False), file=f)

    ui = webapp.build_app()
    callback = next(fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "switch_audit_stage")
    first = callback.fn(task.task_id, "quality")
    assert len(first) == len(callback.outputs)
    assert len(first[1]["rows"]) == 20 and first[1]["pages"] == 8
    assert audit_preview.reason_choices(first[1]["counts"]) == [
        ("重复行比例过高（120 条）", "dup_line_frac"),
        ("文档词数不足（22 条）", "gopher_short_doc"),
        ("短行比例过高（3 条）", "short_line_ratio"),
    ]

    reads = []
    read = audit_preview.read_record

    def tracked_read(filename, offset):
        reads.append(offset)
        return read(filename, offset)

    monkeypatch.setattr(audit_preview, "read_record", tracked_read)
    selected = ["gopher_short_doc", "short_line_ratio"]
    apply = next(fn.fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "page"
                 and len(fn.inputs) == 3 and getattr(fn.inputs[-1], "elem_id", "") == "audit-reasons")
    filtered = apply(task.task_id, "quality", selected)
    assert filtered[0]["total"] == 25 and len(reads) == 20
    assert filtered[0]["rows"][0][1].startswith("record 120 ")
    assert filtered[0]["rows"][0][1].endswith("…")
    reads.clear()
    next_page = next(fn.fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "next_page")
    last = next_page(filtered[0])
    state = last[0]
    assert len(reads) == len(state["locations"]) == len(state["rows"]) == 5
    assert "第 21–25 条" in last[3] and last[-3]["visible"] is False
    assert state["rows"][2][0] == "23"
    assert state["rows"][2][2] == "短行比例过高"
    body, meta = read_detail(state, 2)
    assert body == "ID: 23\n\nrecord 142 " + "内容" * 200
    assert json.loads(meta)["filter_reason"] == "short_line_ratio"
    assert next_page(None)[0] is None
    assert callback.fn(task.task_id, "language")[1]["reasons"] == []


def test_new_exclusions_have_persisted_reasons():
    from datatrove.data import Document
    from scripts.data_clean.data_cleaning import AuditedLanguageFilter, duplicate_output_adapter
    from types import SimpleNamespace

    language_filter = object.__new__(AuditedLanguageFilter)
    language_filter.languages = ["en"]
    language_filter.language_threshold = 0.65
    language_filter.backend = "ft176"
    language_filter.label_only = False
    language_filter.keep_top_pairs_threshold = -1
    for lang, score, reason in [("zh", 0.9, "other_language"), ("en", 0.5, "low_language_score")]:
        language_filter.model = SimpleNamespace(predict=lambda doc: ((lang, score), {"en": score if lang == "en" else 0.0}))
        assert language_filter.filter(Document(text="text", id="1")) == (False, reason)
    doc = Document(text="duplicate", id="2", metadata={"custom": 42})
    assert duplicate_output_adapter(None, doc)["metadata"] == {"custom": 42, "filter_reason": "minhash_duplicate"}

def test_server_access_and_import_scope(task, tmp_path, monkeypatch):
    monkeypatch.setenv("WEBUI_HOST", "0.0.0.0")
    monkeypatch.delenv("WEBUI_AUTH", raising=False)
    monkeypatch.delenv("WEBUI_IMPORT_ROOT", raising=False)
    with pytest.raises(ValueError, match="WEBUI_AUTH"):
        webapp.server_accounts()
    monkeypatch.setenv("WEBUI_AUTH", "")
    with pytest.raises(ValueError, match="WEBUI_AUTH"):
        webapp.server_accounts()
    monkeypatch.setenv("WEBUI_AUTH", "demo:example")
    assert webapp.server_accounts() == [("demo", "example")]
    folder = tmp_path / "imports"
    folder.mkdir()
    (folder / "data.jsonl").write_text('{"text":"example"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="授权"):
        tm.stage_upload(dir_path=folder)
    monkeypatch.setenv("WEBUI_IMPORT_ROOT", str(folder))
    with pytest.raises(ValueError, match="授权"):
        tm.stage_upload(dir_path=tmp_path)
    name = tm.confirm_upload(tm.stage_upload(dir_path=folder), "corpus[1]")
    assert tm.list_workspace_datasets()[0]["name"] == name
    assert tm.create_task_from_workspace(name).count_input_rows() == 1


def test_gc_plot_uses_selected_component(task):
    folder = Path(task.work_dir) / "cdf_gc/1_gc_data/6_normalized_gc"
    folder.mkdir(parents=True)
    (folder / "data.jsonl").write_text(
        '{"score":99,"normalized_gc":{"pos_ent":0.25,"dep_ent":0.75}}\n'
        '{"gc_score":8,"normalized_gc":null}\n', encoding="utf-8")
    assert tm.load_scores(task, "gc:pos_ent") == [0.25]
    assert tm.load_scores(task, "gc:dep_ent") == [0.75]
    assert tm.load_scores(task, "gc:con_ent") == []
    task.save_config({"steps": ["cdf_gc"], "gc_params": {"sample_rate": 0.3}})
    task.set_status("completed")
    summary, stats, _ = handlers.result_view(task)
    assert handlers.has_scores(stats)
    assert "30%" in summary and "Token" in summary


def test_sample_summary_and_preview(task):
    from preview import load_page, new_preview, read_detail

    task.save_config({"steps": ["fcd"], "sample": {"method": "hard", "sample_rate": 0.5}})
    task.set_status("completed")
    folder = Path(task.work_dir) / "fcd/annotated"
    folder.mkdir(parents=True)
    row = '{"text":"example","metadata":{"fcd_score":0.123456}}\n'
    (folder / "data.jsonl").write_text(row * 10, encoding="utf-8")
    (Path(task.input_dir) / "data.jsonl").write_text(row * 23, encoding="utf-8")
    (Path(task.output_dir) / "data.jsonl").write_text(row * 4, encoding="utf-8")
    summary = handlers.result_view(task)[0]
    assert all(rate in summary for rate in ("17.4%", "50%", "40.0%"))
    state = load_page(new_preview(task.output_dir))
    assert state["rows"][0][-1].startswith("FCD 0.1235")
    assert "0.123456" in read_detail(state, 0)[1]


def test_rule_defaults_and_form_round_trip(task):
    from workbench_form import FIELDS, active_stages, config_fields

    old = {"steps": ["data_clean", "fcd"], "languages": ["en"]}
    task.save_config(old)
    fields = config_fields(old)
    assert all(fields[key] for key in tm.CLEAN_RULES)
    assert handlers.config_values(task) == list(fields.values())
    assert active_stages(old) == ["language", "quality", "dedup"]
    assert not fields["sample"]

    fields.update(language_filter=False, languages=[], gopher_quality=False, minhash=False, pii=False)
    controls = dict(zip(FIELDS, handlers.config_controls(list(fields.values())), strict=True))
    assert not controls["languages"]["interactive"]
    assert not controls["language_score"]["interactive"]
    assert controls["gopher_quality"]["interactive"]
    config = handlers.make_config(*fields.values())
    assert config["clean_rules"]["language_match"]  # Remember choices under a disabled parent.
    assert config_fields(config) == fields
    assert active_stages(config) == ["quality"]
    assert "sample" not in config
    fields.update(quality_filter=False, language_filter=True)
    with pytest.raises(Exception, match="请选择要保留的语言"):
        handlers.make_config(*fields.values())
    fields["language_match"] = False
    controls = dict(zip(FIELDS, handlers.config_controls(list(fields.values())), strict=True))
    assert controls["language_score"]["interactive"]
    assert not controls["gopher_repetition"]["interactive"]
    assert not controls["fineweb_quality"]["interactive"]
    assert active_stages(handlers.make_config(*fields.values())) == ["language"]


def test_disabled_stages_hidden_in_statistics_and_audit(task):
    task.save_config({"steps": ["data_clean"], "clean_rules": {"language_filter": False, "minhash": False}})
    task.set_status("completed")
    assert handlers.result_view(task)[1] == [["输入", 0], ["质量过滤后", 0], ["最终输出", 0]]
    ui = webapp.build_app()
    render = next(fn for fn in ui.fns.values() if fn.fn and fn.fn.__name__ == "render")
    updates = render.fn("", task.task_id, "task", {})
    audit = next(update for component, update in zip(render.outputs, updates, strict=True)
                 if getattr(component, "label", None) == "清洗阶段")
    assert audit["value"] == "quality"
    assert audit["choices"] == [("质量过滤", "quality")]


def test_gc_score_first_and_legacy_inline_sampling(task, monkeypatch, tmp_path):
    import workbench_form as form

    fields = form.config_fields({})
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.touch()
    fields.update(score="cdf_gc", languages=["zh"], tokenizer=str(tokenizer))
    monkeypatch.setattr(form, "validate_gpu", lambda _: None)
    config = handlers.make_config(*fields.values())
    assert config["gc_params"]["score_only"]
    task.save_config(config)
    task.set_status("completed")
    assert "目标采样率" not in handlers.result_view(task)[0]
    fields.update(sample=True, sample_rate=0.35)
    config = handlers.make_config(*fields.values())
    assert config["gc_params"]["score_only"]
    assert config["steps"] == ["data_clean", "count_tokens", "cdf_gc", "sample"]
    assert config["sample"]["sample_rate"] == 0.35
    config = {"steps": ["cdf_gc"], "gc_params": {"sample_rate": 0.35}}
    assert form.config_fields(config)["sample"]
    assert form.config_fields(config)["unit"] == "token"
    task.save_config(config)
    assert "35%" in handlers.result_view(task)[0]


def test_launch_sampling_from_scores_and_reconfigure_without_rescoring(task, monkeypatch):
    from workbench_form import config_fields

    root = Path(task.work_dir) / "fcd"
    (root / "annotated").mkdir(parents=True)
    (root / "fcd_score").mkdir()
    (root / "fcd_score/00000.json").write_text("[0.1, 0.9]", encoding="utf-8")
    (root / "annotated/a.jsonl").write_text(
        '{"text":"a","metadata":{"fcd_score":0.1}}\n{"text":"b","metadata":{"fcd_score":0.9}}\n', encoding="utf-8")
    task.save_config({"steps": ["fcd"]})
    task.set_status("completed")
    launches = []
    monkeypatch.setattr(webapp, "run_pipeline_async", lambda *args: launches.append(args))
    ui = webapp.build_app()
    callbacks = {fn.fn.__name__: fn.fn for fn in ui.fns.values() if fn.fn}
    _, child_id, mode = callbacks["launch_sample"](task.task_id, "hard", 0.5)
    child, config, _ = launches[0]
    assert mode == "task" and child_id == child.task_id != task.task_id
    assert config["steps"] == ["sample"] and config["source_task"] == task.task_id
    assert task.load_config() == {"steps": ["fcd"]}
    fields = config_fields(config)
    fields.update(method="random", sample_rate=0.25)
    child.set_status("completed")
    callbacks["start_task"](child_id, True, *fields.values())
    rerun = launches[1][1]
    assert rerun["steps"] == ["sample"]
    assert rerun["sample"] == tm.sampling_params("fcd", "random", 0.25)
    drafts = {child_id: list(fields.values()), task.task_id: handlers.config_values(task)}
    with pytest.raises(webapp.gr.Error, match="重新确认"):
        callbacks["remove_task"](task.task_id, "", drafts, child_id)
    assert Path(task.task_dir).exists() and Path(child.task_dir).exists()
    remaining = callbacks["remove_task"](child_id, "", drafts, child_id)[-1]
    assert list(remaining) == [task.task_id]
