"""Datatrove workbench. Component events own selection and panel state."""

import os
import zipfile
from html import escape
from pathlib import Path

import gradio as gr

from styles import CUSTOM_CSS
from presentation import DATA, TASKS, brand, distribution_art, statistics_table, welcome
from workbench_form import (
    ResultSampler, WorkbenchForm, active_stages, score_kind,
)
from record_stats import RecordStats, folder_stats
from sampling import source_stats
from preview import Preview, SCROLL_JS, new_preview
from cleaning_audit import STAGES, exclusion_source
from handlers import (
    config_values, dataset_choices, task_choices, next_dataset_name,
    status_html, result_view, scored_rows, make_config, plot_scores,
)
from task_manager import (
    RUN_LOCK, Task, WORKSPACE_DIR, stage_upload, confirm_upload, cancel_upload,
    create_sampling_task,
    create_task_from_workspace, run_pipeline_async, rename_dataset,
    save_output_as_dataset, delete_task, list_tasks, validate_dataset_name,
)

APP_TITLE = "领域大模型训练数据筛选与质量评估平台"


def parse_auth(value):
    if not value:
        return []
    accounts = []
    for pair in value.split(","):
        username, separator, password = pair.strip().partition(":")
        if not separator or not username or not password:
            raise ValueError("WEBUI_AUTH 需要使用 用户名:密码 格式，多个账号以逗号分隔")
        accounts.append((username, password))
    return accounts


def server_accounts():
    host = os.getenv("WEBUI_HOST", "127.0.0.1")
    accounts = parse_auth(os.getenv("WEBUI_AUTH", "admin:datatrove2024"))
    if host not in ("127.0.0.1", "localhost", "::1") and (
        not accounts or ("admin", "datatrove2024") in accounts
    ):
        raise ValueError("对外监听时必须设置 WEBUI_AUTH 并更换默认密码")
    return accounts


def build_app():
    with gr.Blocks(title=APP_TITLE, fill_width=True) as app:
        current_dataset = gr.State("")
        current_task = gr.State("")
        current_mode = gr.State("idle")
        last_status = gr.State(None)
        drafts = gr.State({})
        delete_target = gr.State("")
        gr.HTML(brand(APP_TITLE), elem_id="brand")
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=0, min_width=270, elem_id="sidebar"):
                with gr.Column(elem_classes="sidebar-section"):
                    gr.HTML(f'<div class="sidebar-label">{DATA}数据集</div>', elem_classes="section-heading")
                    with gr.Column(elem_classes="sidebar-scroll"):
                        datasets = gr.Radio(choices=dataset_choices(), label="数据集", show_label=False,
                                            elem_classes="item-list", interactive=True)
                    add_dataset = gr.Button("＋ 添加数据集", elem_classes="add-button", elem_id="add-dataset")
                with gr.Column(elem_classes="sidebar-section"):
                    gr.HTML(f'<div class="sidebar-label">{TASKS}任务</div>', elem_classes="section-heading")
                    with gr.Column(elem_classes="sidebar-scroll"):
                        tasks = gr.Radio(choices=task_choices(), label="任务", show_label=False,
                                         elem_classes="item-list", interactive=True)
                refresh_lists = gr.Button("刷新列表", size="sm")

            with gr.Column(scale=1, elem_id="main-panel"):
                with gr.Column(visible=True, elem_classes="idle-panel") as idle_panel:
                    with gr.Column(elem_id="welcome"):
                        gr.HTML('<h2>数据工作台</h2><p>导入训练语料，或从左侧选择已有任务继续分析。</p>')
                        welcome_add = gr.Button("添加数据集", variant="primary", elem_id="welcome-add")
                        gr.HTML(distribution_art(), elem_id="illustration")
                    gr.HTML(welcome())
                with gr.Column(visible=False, elem_id="dataset-panel") as dataset_panel:
                    dataset_header = gr.HTML()
                    with gr.Row(elem_classes="name-actions"):
                        dataset_new_name = gr.Textbox(label="数据集名称", scale=5, max_lines=1)
                        rename_ds = gr.Button("重命名", scale=1)
                    create_task = gr.Button("使用此数据集新建任务", variant="primary")
                    dataset_preview = Preview("dataset")
                with gr.Column(visible=False) as task_panel:
                    with gr.Row(elem_classes="task-heading"):
                        task_status = gr.HTML(elem_id="task-status", min_width=0)
                        edit_name = gr.Button("重命名", size="sm", scale=0, min_width=74, elem_id="edit-task")
                        refresh_task = gr.Button("刷新状态", size="sm", scale=0, min_width=86)
                        delete_job = gr.Button("删除任务", size="sm", scale=0, min_width=82, elem_id="delete-task")
                    with gr.Row(visible=False, elem_classes="name-actions", elem_id="edit-task-name") as name_editor:
                        task_new_name = gr.Textbox(label="任务名称", scale=5, max_lines=1)
                        rename_job = gr.Button("保存名称", variant="primary", scale=1)
                        cancel_name = gr.Button("取消", scale=1)
                    with gr.Group(visible=False) as delete_dialog:
                        gr.Markdown("删除后将移除此任务的输入副本、日志和结果。原始数据集保留。")
                        with gr.Row():
                            confirm_delete = gr.Button("确认删除", variant="stop")
                            cancel_delete = gr.Button("取消")
                    with gr.Tabs(elem_classes="task-tabs") as task_tabs:
                        with gr.Tab("配置与运行", id="config", render_children=True):
                            task_input_info = gr.HTML()
                            form = WorkbenchForm()
                            rerun_ack = gr.Checkbox(label="我确认重新运行，替换此任务的旧结果", value=False, visible=False)
                            with gr.Row(elem_classes="run-actions"):
                                form.feedback.render()
                                start = gr.Button("开始处理", variant="primary")
                                resume = gr.Button("继续运行")
                                stop = gr.Button("停止", variant="stop", interactive=False)
                        with gr.Tab("结果与分析", id="results", render_children=True):
                            result_summary = gr.HTML()
                            with gr.Row(elem_classes="export-actions"):
                                download = gr.Button("下载结果 ZIP")
                                save = gr.Button("保存为数据集")
                            download_file = gr.File(label="下载文件", interactive=False, visible=False)
                            with gr.Group(visible=False) as save_dialog:
                                save_name = gr.Textbox(label="新数据集名称")
                                with gr.Row():
                                    confirm_save = gr.Button("确认保存", variant="primary")
                                    cancel_save = gr.Button("取消")
                            result_preview = Preview("result", visible=False)
                            with gr.Accordion("分数分布", open=False, visible=False) as score_section:
                                score_type = gr.Dropdown(
                                    [("FCD", "fcd"), ("GC · 综合分数", "gc:score"), ("GC · 词性熵", "gc:pos_ent"),
                                     ("GC · 实词熵", "gc:con_ent"), ("GC · 依存熵", "gc:dep_ent"),
                                     ("GC · 依存树高度", "gc:avg_dep_height"), ("GC · 依存距离", "gc:avg_dep_dis")],
                                    value="fcd", label="分数类型")
                                gr.Markdown("横轴为采样前的分数。左图展示分数分布，右图展示文档累计占比。", elem_classes="helper")
                                plot = gr.Button("绘制分布")
                                score_plot = gr.Plot(show_label=False)
                            with gr.Column(visible=False, elem_id="resample") as sample_section:
                                gr.HTML("<h3>从已有任务采样</h3>")
                                sampler = ResultSampler()
                                sample_now = gr.Button("新建采样任务", variant="primary")
                            result_stats = gr.HTML(visible=False, elem_classes="stats-table")
                            with gr.Column(visible=False, elem_id="cleaning-audit") as audit_section:
                                gr.HTML('<h3>清洗详情</h3><p class="muted">查看被移除的原文及首个未通过的规则。'
                                        '采样未选中的文档不计入清洗。</p>')
                                audit_stage = gr.Radio(choices=[(label, key) for key, label in STAGES.items()],
                                                       value="language", label="清洗阶段", show_label=False)
                                audit_preview = Preview("audit", audit=True)
                        with gr.Tab("运行日志", id="logs", render_children=True):
                            gr.Markdown("每 3 秒更新运行状态与最近日志。切换任务不会中断处理。", elem_classes="helper")
                            logs = gr.Textbox(label="运行日志", lines=20, max_lines=24, interactive=False, elem_classes="log-area")
        # Modal is a sibling of the workspace, never a child of a clipped sidebar.
        with gr.Column(visible=False, elem_id="dataset-modal") as add_dialog:
            with gr.Column(elem_id="dataset-dialog-card", min_width=0):
                gr.HTML('<h2>添加数据集</h2><p class="muted">支持多个 JSONL 文件或包含 JSONL 的 ZIP 压缩包。</p>')
                upload = gr.File(show_label=False, file_count="multiple", elem_id="dataset-upload",
                                 file_types=[".jsonl", ".zip"], type="filepath", height=150)
                directory = gr.Textbox(label="或使用服务器目录", placeholder="/data/corpus",
                                       visible=bool(os.getenv("WEBUI_IMPORT_ROOT")) or
                                       os.getenv("WEBUI_HOST", "127.0.0.1") in ("127.0.0.1", "localhost", "::1"))
                new_name = gr.Textbox(label="数据集名称", elem_id="new-dataset-name")
                gr.Markdown("每行一个 JSON 对象，必须包含非空的 `text` 字符串。", elem_classes="helper")
                with gr.Row(elem_classes="dialog-actions"):
                    cancel_add = gr.Button("取消", elem_id="cancel-dataset", scale=1)
                    confirm_add = gr.Button("确认导入", variant="primary", scale=2)
        timer = gr.Timer(3)
        all_score_choices = score_type.choices

        def score_options(kinds, components):
            choices = [choice for choice in all_score_choices
                       if ("fcd" in kinds and choice[1] == "fcd")
                       or ("cdf_gc" in kinds and choice[1].startswith("gc:")
                           and (components or choice[1] == "gc:score"))]
            return gr.update(choices=choices, value=choices[0][1] if choices else None, visible=len(choices) > 1)

        def sample_view(task, stats, reset):
            if not reset:
                return [gr.skip()] * (2 + len(sampler.outputs))
            choices = [(f'{t["display_name"]} · #{t["task_id"][5:]}', t["task_id"])
                       for t in list_tasks() if t["status"] == "completed"] if task else []
            return [gr.update(visible=bool(task) and stats.docs > 0),
                    gr.update(choices=choices, value=task.task_id if task else None),
                    *sampler.updates(stats, task.load_config() if task else {})]

        selection = [current_dataset, current_task, current_mode]
        task_outputs = [
            task_status, logs, result_summary, result_stats, start, resume, stop, download, save, last_status,
            score_section, delete_job, score_type, rerun_ack, sample_section, sampler.source,
            *sampler.outputs, *form.outputs, audit_section, audit_stage,
            audit_preview.section, *audit_preview.outputs, result_preview.section, *result_preview.outputs,
        ]
        view_outputs = [
            datasets, tasks, create_task, idle_panel, dataset_panel, task_panel, dataset_header, dataset_new_name,
            name_editor, task_new_name, task_input_info, download_file, score_plot, delete_dialog, delete_target, save_dialog,
            dataset_preview.section, *dataset_preview.outputs, *task_outputs,
        ]

        def task_view(task, state, task_drafts, *, restore=False, reset=True):
            status = state.get("status")
            busy = status in ("running", "stopping")
            done = status == "completed"
            config = task.load_config() if task else {}
            values = task_drafts.get(task.task_id) if task else None
            if not values:
                values = config_values(task)
            sampling = bool(config.get("source_task"))
            summary, stats, output = result_view(task) if task else ("", [], 0)
            stages = active_stages(config) if done else []
            population = source_stats(task) if done else RecordStats()
            kinds = set(population.scores)
            if scored_rows(stats) and score_kind(config) != "none":
                kinds.add(score_kind(config))
            inputs = folder_stats(task.input_dir) if task else RecordStats()
            return [
                status_html(task, state) if task else "", task.get_log() if task else "", summary,
                gr.update(value=statistics_table(stats), visible=done),
                gr.update(value="开始处理" if status == "created" else "重新运行",
                          interactive=bool(task) and not busy, visible=not busy),
                gr.update(visible=status in ("error", "stopped"), interactive=not busy),
                gr.update(visible=busy, interactive=status == "running"),
                gr.update(interactive=done and bool(output)), gr.update(interactive=done and bool(output)), state,
                gr.update(visible=bool(kinds)), gr.update(interactive=not busy),
                score_options(kinds, population.gc_components or "cdf_gc" in config.get("steps", []))
                if reset else gr.skip(),
                gr.update(value=False, visible=bool(task) and status != "created" and not busy) if reset else gr.skip(),
                *sample_view(task if done else None, population, reset),
                *form.updates(values, busy, sampling, restore, inputs),
                gr.update(visible=bool(stages)),
                gr.update(choices=[(STAGES[key], key) for key in stages], value=stages[0] if stages else None)
                if reset else gr.skip(),
                *(audit_preview.reset() if reset else [gr.skip()] * (1 + len(audit_preview.outputs))),
                *(result_preview.reset(bool(output)) if reset else
                  [gr.update(visible=bool(output))] + [gr.skip()] * len(result_preview.outputs)),
            ]

        def render(ds, tid, mode, task_drafts):
            task = Task(tid) if tid else None
            state = task.get_status() if task else {}
            dataset_path = Path(WORKSPACE_DIR) / ds if ds else None
            header = ""
            if ds and mode == "dataset" and dataset_path.is_dir():
                count = len(list(dataset_path.glob("*.jsonl")))
                header = f'<h2>{escape(ds)}</h2><p class="muted">{count} 个文件 · JSONL 数据集</p>'
            info = ""
            if task:
                config = task.load_config()
                source = "输入副本"
                if config.get("source_task"):
                    source = f'采样副本 · 来自任务 {escape(config["source_task"][5:])}'
                info = f'<div class="input-summary">{source} · {task.count_input_rows():,} 条文档 · {task.count_input_files()} 个文件</div>'
            return [
                gr.update(choices=dataset_choices(), value=ds if mode == "dataset" else None),
                gr.update(choices=task_choices(), value=tid or None),
                gr.update(interactive=bool(ds) and mode == "dataset"),
                gr.update(visible=mode == "idle"), gr.update(visible=mode == "dataset"),
                gr.update(visible=mode == "task"), header, ds,
                gr.update(visible=False), task.get_display_name() if task else "", info,
                gr.update(value=None, visible=False), None, gr.update(visible=False), "", gr.update(visible=False),
                *dataset_preview.reset(), *task_view(task, state, task_drafts, restore=True),
            ]

        def show_view(event):
            event = event.success(render, selection + [drafts], view_outputs,
                                  show_progress="hidden", concurrency_id="view-state")
            # Mount the task panel before selecting a tab; switching a tab while
            # its parent is hidden leaves Gradio's lazy tab body unmounted.
            return event.success(
                lambda tid: gr.update(selected="results" if tid and Task(tid).get_status().get("status") == "completed" else "config"),
                current_task, task_tabs, show_progress="hidden",
            ).success(
                fn=None, js="() => document.getElementById('main-panel')?.scrollTo({top: 0})",
            )

        show_view(datasets.input(lambda ds: (ds or "", "", "dataset" if ds else "idle"),
                                 datasets, selection, show_progress="hidden", concurrency_id="view-state"))
        show_view(tasks.input(lambda tid: ("", tid or "", "task" if tid else "idle"),
                              tasks, selection, show_progress="hidden", concurrency_id="view-state"))

        def remember_config(tid, task_drafts, *values):
            task = Task(tid) if tid else None
            busy = task and task.get_status().get("status") in ("running", "stopping")
            sampling = task and bool(task.load_config().get("source_task"))
            if tid and not busy:
                task_drafts = {**task_drafts, tid: list(values)}
            stats = folder_stats(task.input_dir) if task else RecordStats()
            return [task_drafts, *form.updates(values, busy, sampling, stats=stats)]

        gr.on([control.input for control in form.inputs], remember_config,
              [current_task, drafts, *form.inputs], [drafts, *form.outputs],
              show_progress="hidden", concurrency_id="view-state", trigger_mode="always_last")

        def new_task(ds, mode):
            if not ds or mode != "dataset":
                raise gr.Error("请先选择要处理的数据集")
            try:
                task = create_task_from_workspace(ds)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            return ds, task.task_id, "task"

        show_view(create_task.click(new_task, [current_dataset, current_mode], selection, concurrency_id="view-state"))
        def refresh_choices():
            return gr.update(choices=dataset_choices()), gr.update(choices=task_choices())

        for event in (app.load, refresh_lists.click):
            event(refresh_choices, outputs=[datasets, tasks], show_progress="hidden",
                  concurrency_id="view-state")
        gr.on([add_dataset.click, welcome_add.click], lambda: (gr.update(visible=True), None, "", next_dataset_name()),
                          outputs=[add_dialog, upload, directory, new_name], show_progress="hidden")
        cancel_add.click(lambda: (gr.update(visible=False), None, ""),
                         outputs=[add_dialog, upload, directory], show_progress="hidden")

        def import_dataset(files, path, name):
            staging = None
            try:
                validate_dataset_name(name)
                if files and path and path.strip():
                    raise ValueError("请只选择一种导入方式：上传文件，或填写服务器目录")
                staging = stage_upload(files, path)
                name = confirm_upload(staging, name)
            except (ValueError, OSError, UnicodeError, zipfile.BadZipFile) as exc:
                cancel_upload(staging)
                raise gr.Error(str(exc)) from exc
            gr.Info(f"已导入数据集：{name}")
            return name, "", "dataset", gr.update(visible=False), None, ""

        show_view(confirm_add.click(import_dataset, [upload, directory, new_name],
                                    selection + [add_dialog, upload, directory]))

        def rename_data(ds, name, tid, mode):
            try:
                if not rename_dataset(ds, name) and ds != name.strip():
                    raise ValueError("重命名失败：名称已存在或原数据集不存在")
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            return name.strip(), tid, mode

        show_view(rename_ds.click(rename_data, [current_dataset, dataset_new_name, current_task, current_mode], selection))

        def rename_task(tid, name):
            if not name.strip():
                raise gr.Error("任务名称不能为空")
            Task(tid).set_display_name(name)
            gr.Info("任务已重命名", duration=2)
            return status_html(Task(tid)), gr.update(choices=task_choices(), value=tid), name.strip(), gr.update(visible=False)

        edit_name.click(lambda tid: (gr.update(visible=True), Task(tid).get_display_name()),
                        current_task, [name_editor, task_new_name], concurrency_id="view-state",
                        show_progress="hidden").success(fn=None, js="""() => requestAnimationFrame(() => {
                            const field = document.querySelector('#edit-task-name textarea, #edit-task-name input');
                            field?.focus(); field?.select();
                        })""")
        cancel_name.click(lambda: gr.update(visible=False), outputs=name_editor, show_progress="hidden")
        gr.on([rename_job.click, task_new_name.submit], rename_task, [current_task, task_new_name],
              [task_status, tasks, task_new_name, name_editor], concurrency_id="view-state", show_progress="hidden")
        delete_job.click(lambda tid: (gr.update(visible=True), tid), current_task, [delete_dialog, delete_target],
                         concurrency_id="view-state")
        cancel_delete.click(lambda: (gr.update(visible=False), ""), outputs=[delete_dialog, delete_target],
                            concurrency_id="view-state")

        def remove_task(tid, ds, task_drafts, target):
            if not tid or tid != target:
                raise gr.Error("当前任务已切换，请重新确认要删除的任务")
            try:
                if not delete_task(tid):
                    raise gr.Error("该任务已不存在，请刷新列表")
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            # The next task can reuse this ID, including a new sampling task.
            remaining = {key: value for key, value in task_drafts.items() if key != tid}
            return ds, "", "dataset" if ds else "idle", remaining

        show_view(confirm_delete.click(remove_task, [current_task, current_dataset, drafts, delete_target],
                                       [*selection, drafts], concurrency_id="view-state"))

        def start_task(tid, acknowledged, *values):
            if not tid:
                raise gr.Error("请先选择任务")
            if Task(tid).get_status().get("status") != "created" and not acknowledged:
                raise gr.Error("请先勾选确认替换旧结果")
            task = Task(tid)
            try:
                config = make_config(*values, previous=task.load_config(), stats=folder_stats(task.input_dir))
                run_pipeline_async(task, config, config["workers"])
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            gr.Info("任务已启动", duration=2)

        show_view(start.click(start_task, [current_task, rerun_ack, *form.inputs],
                              concurrency_id="view-state"))

        def describe_sampling(tid, *values):
            if not tid:
                return [gr.skip()] * len(sampler.outputs)
            task = Task(tid)
            return sampler.updates(source_stats(task), task.load_config(), values or None)

        sampler.source.input(describe_sampling, sampler.source, sampler.outputs,
                             show_progress="hidden", concurrency_id="view-state")
        gr.on([field.input for field in [*sampler.params, sampler.count]], describe_sampling,
              [sampler.source, *sampler.inputs], sampler.outputs, show_progress="hidden",
              concurrency_id="view-state", trigger_mode="always_last")

        def launch_sample(tid, method, rate, kind=None, unit=None, direction="high", hard_ratio=0.5,
                          seed=42, count_tokens=False, tokenizer_path=""):
            if not tid:
                raise gr.Error("请先选择来源任务")
            try:
                with RUN_LOCK:
                    task = create_sampling_task(Task(tid), method, rate, kind, unit, direction,
                                                hard_ratio, seed, count_tokens, tokenizer_path)
                    config = task.load_config()
                    run_pipeline_async(task, config, config["workers"])
            except (OSError, ValueError) as exc:
                raise gr.Error(str(exc)) from exc
            gr.Info("已创建独立采样任务，原任务结果已保留", duration=2)
            return "", task.task_id, "task"

        show_view(sample_now.click(launch_sample, [sampler.source, *sampler.inputs],
                                   selection, concurrency_id="view-state"))

        def resume_task(tid, task_drafts):
            task = Task(tid)
            config = task.load_config()
            if not config or task.get_status().get("status") not in ("error", "stopped"):
                raise gr.Error("只有失败或停止的任务可以继续运行")
            config["rerun"] = False
            try:
                run_pipeline_async(task, config, config.get("workers", 4))
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            gr.Info("继续运行已恢复上次运行配置")
            return {key: value for key, value in task_drafts.items() if key != tid}

        show_view(resume.click(resume_task, [current_task, drafts], drafts,
                               concurrency_id="view-state"))
        show_view(stop.click(lambda tid: Task(tid).stop(), current_task))

        def poll(tid, previous, task_drafts, force=False):
            # Keep the task list current even when browsing another dataset.
            choices = gr.update(choices=task_choices())
            task = Task(tid) if tid else None
            state = task.get_status() if task else {}
            if not task or (state == previous and not force):
                changes = [gr.skip() for _ in poll_outputs]
                changes[0] = choices
                if task and state.get("status") in ("running", "stopping"):
                    # Individual executor tasks finish without changing the pipeline status.
                    changes[poll_outputs.index(task_status)] = status_html(task, state)
                    changes[poll_outputs.index(logs)] = task.get_log()
                return changes
            completed = state.get("status") == "completed" and previous and previous.get("status") in ("running", "stopping")
            return [
                choices, gr.update(selected="results") if completed else gr.skip(),
                gr.update(choices=dataset_choices()),
                *task_view(task, state, task_drafts, reset=state != previous),
            ]

        poll_outputs = [tasks, task_tabs, datasets, *task_outputs]
        timer.tick(poll, [current_task, last_status, drafts], poll_outputs,
                   show_progress="hidden", concurrency_id="view-state")
        refresh_task.click(lambda tid, previous, saved: poll(tid, previous, saved, force=True),
                           [current_task, last_status, drafts], poll_outputs,
                           show_progress="hidden", concurrency_id="view-state")

        dataset_preview.bind(
            lambda ds, tid, mode: Path(WORKSPACE_DIR) / ds if ds and mode == "dataset" else None, selection)
        result_preview.bind(
            lambda ds, tid, mode: Task(tid).output_dir
            if tid and mode == "task" and Task(tid).get_status().get("status") == "completed" else None, selection)
        audit_preview.bind(
            lambda tid, stage: exclusion_source(Task(tid).work_dir, stage)
            if tid and Task(tid).get_status().get("status") == "completed" else None,
            [current_task, audit_stage])
        def switch_audit_stage(tid, stage):
            if not tid or Task(tid).get_status().get("status") != "completed":
                return audit_preview.reset(False)
            page = audit_preview.page(new_preview(exclusion_source(Task(tid).work_dir, stage)))
            return [gr.update(open=True)] + page[:4] + audit_preview.cleared()[4:]

        audit_stage.input(switch_audit_stage, [current_task, audit_stage],
                          [audit_preview.section] + audit_preview.outputs,
                          show_progress="hidden", concurrency_id="view-state")
        app.load(fn=None, js=SCROLL_JS)

        def download_result(tid):
            task = Task(tid)
            if task.get_status().get("status") != "completed":
                raise gr.Error("任务尚未完成")
            archive = task.get_output_archive()
            if not archive:
                raise gr.Error("没有可下载的结果")
            return gr.update(value=archive, visible=True)

        download.click(download_result, current_task, download_file)
        save.click(lambda tid: (gr.update(visible=True), Task(tid).get_display_name() + "_结果"),
                   current_task, [save_dialog, save_name])
        cancel_save.click(lambda: gr.update(visible=False), outputs=save_dialog)

        def save_result(tid, name):
            if Task(tid).get_status().get("status") != "completed":
                raise gr.Error("任务尚未完成")
            try:
                result = save_output_as_dataset(Task(tid), name)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            if not result:
                raise gr.Error("输出为 0 条，没有可保存的数据")
            gr.Info(f"已保存为数据集：{result}")
            return result, "", "dataset"

        show_view(confirm_save.click(save_result, [current_task, save_name], selection))
        score_type.input(lambda: None, outputs=score_plot, show_progress="hidden", concurrency_id="view-state")
        plot.click(plot_scores, [current_task, score_type], score_plot, concurrency_id="view-state")
        app.load(fn=None, js="""() => {
            if (window.__datasetDialogKeys) return;
            window.__datasetDialogKeys = true;
            let opened = false, opener;
            // Drag feedback must also work when the browser suppresses :hover.
            document.addEventListener('dragover', event => {
                const area = event.target.closest?.('#dataset-upload .upload-container');
                if (area) area.dataset.dragActive = 'true';
            }, true);
            for (const type of ['dragleave', 'drop', 'dragend']) {
                document.addEventListener(type, event => {
                    const area = document.querySelector('#dataset-upload [data-drag-active]');
                    if (area && !area.contains(event.relatedTarget)) delete area.dataset.dragActive;
                }, true);
            }
            const syncDialog = () => {
                const modal = document.getElementById('dataset-modal');
                const visible = !!modal?.getClientRects().length;
                if (visible === opened) return;
                opened = visible;
                const workspace = document.getElementById('workspace');
                if (visible) opener = document.activeElement;
                if (workspace) workspace.inert = visible;
                if (visible) {
                    modal.setAttribute('role', 'dialog');
                    modal.setAttribute('aria-modal', 'true');
                    modal.setAttribute('aria-label', '添加数据集');
                    requestAnimationFrame(() => {
                        document.querySelector('#new-dataset-name textarea, #new-dataset-name input')?.focus();
                    });
                } else {
                    (opener?.closest('button') || document.getElementById('add-dataset'))?.focus();
                }
            };
            new MutationObserver(syncDialog).observe(document.body, {
                childList: true, subtree: true, attributes: true, attributeFilter: ['style', 'class']
            });
            syncDialog();
            document.addEventListener('keydown', (event) => {
                const modal = document.getElementById('dataset-modal');
                if (!modal || !modal.getClientRects().length) return;
                if (event.key === 'Escape') {
                    event.preventDefault();
                    document.getElementById('cancel-dataset')?.click();
                }
                if (event.key === 'Tab') {
                    const items = [...modal.querySelectorAll('button, input, textarea, [tabindex="0"]')]
                        .filter(el => !el.disabled && el.getClientRects().length);
                    const first = items[0], last = items[items.length - 1];
                    if (!modal.contains(document.activeElement) ||
                        (!event.shiftKey && document.activeElement === last)) {
                        event.preventDefault(); first?.focus();
                    } else if (event.shiftKey && document.activeElement === first) {
                        event.preventDefault(); last?.focus();
                    }
                }
            });
        }""")
    return app


if __name__ == "__main__":
    accounts = server_accounts()
    # The worker belongs to this server process; stale running states cannot resume
    # by themselves after a server restart.
    for task in list_tasks():
        if task["status"] in ("running", "stopping"):
            Task(task["task_id"]).set_status("stopped", detail="服务已重启，可继续运行任务")
    build_app().launch(
        server_name=os.environ.get("WEBUI_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("WEBUI_PORT", "7860")),
        auth=accounts or None,
        auth_message=f"{APP_TITLE} · 请登录",
        share=False, css=CUSTOM_CSS,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                             font=["system-ui", "sans-serif"]),
    )
