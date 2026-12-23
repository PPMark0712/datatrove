"""Presentation helpers shared by the dataset and task views."""

from html import escape
from pathlib import Path

import gradio as gr

from workbench_form import active_stages, score_kind
from workbench_form import config_controls as config_controls, config_hint as config_hint
from workbench_form import config_values as config_values, make_config as make_config
from task_manager import Task, list_tasks, list_workspace_datasets, load_scores, plot_score_distribution, count_jsonl_rows


STATUS_NAMES = {
    "created": "待配置", "running": "运行中", "stopping": "停止中",
    "completed": "已完成", "error": "失败", "stopped": "已停止", "unknown": "未知",
}
STEP_NAMES = {
    "split": "输入分片", "data_clean": "数据清洗", "calc_fcd": "FCD 评分",
    "calc_cdf_gc": "CDF-GC 评分", "sample": "采样", "merge_output": "整理结果",
}


def dataset_choices():
    return [(f'{d["name"]} · {d["n_files"]} 个文件', d["name"]) for d in list_workspace_datasets()]


def task_choices():
    return [(f'{t["display_name"]} · {STATUS_NAMES.get(t["status"], t["status"])}', t["task_id"])
            for t in list_tasks()]


def next_dataset_name():
    names = {d["name"] for d in list_workspace_datasets()}
    number = 1
    while f"数据集{number}" in names:
        number += 1
    return f"数据集{number}"


def row_count(paths):
    return count_jsonl_rows(paths)


def progress_html(progress):
    step = STEP_NAMES.get(progress["step"], "准备任务")
    labels = []
    if progress["index"] and progress["count"] > 1:
        labels.append(f'第 {progress["index"]} / {progress["count"]} 步')
    labels.append(step)
    if progress["stage"]:
        labels.append(progress["stage"])
    caption = escape(" · ".join(labels))
    done, total = progress["done"], progress["total"]
    counter = f"已完成 {done:,} / {total:,} 个子任务" if total else ""
    # The executor publishes its task count after initialization. Until then the
    # native progress element has no value, so it announces no false percentage.
    attrs = f'max="{total}" value="{done}"' if total else ""
    return (
        '<div class="task-progress"><div class="progress-caption">'
        f'<span>{caption}</span><span>{counter}</span></div>'
        f'<progress aria-label="{caption}" {attrs}></progress></div>'
    )


def status_html(task, status=None):
    status = task.get_status() if status is None else status
    state = status.get("status", "unknown")
    step = STEP_NAMES.get(status.get("step"), status.get("step", ""))
    detail = status.get("detail", "")
    progress = ""
    if state in ("running", "stopping"):
        progress = progress_html(task.get_progress(status))
        step = detail = ""
    if detail == "Pipeline finished successfully":
        detail = "处理完成，可预览或导出结果"
    return (
        f'<div class="status-line"><strong>{escape(task.get_display_name())}</strong>'
        f'<span class="badge badge-{escape(state)}">'
        f'{STATUS_NAMES.get(state, escape(state))}</span>'
        + (f'<span>{escape(step)}</span>' if step else "")
        + "</div>" + progress
        + (f'<div class="muted">{escape(detail)}</div>' if detail else "")
    )


SCORE_LABELS = {"fcd": "FCD 打分后（采样前）", "cdf_gc": "GC 打分后（采样前）"}


def scored_rows(stats):
    return next((count for label, count in stats if label in SCORE_LABELS.values()), 0)


def has_scores(stats):
    return scored_rows(stats) > 0


def result_view(task):
    state = task.get_status().get("status")
    if state != "completed":
        messages = {
            "created": "尚未运行。请在「配置与运行」中设置处理步骤并开始处理。",
            "running": "处理完成后将自动显示结果。可在「运行日志」中查看详情。",
            "stopping": "正在停止任务，结果尚未生成。",
            "stopped": "任务已停止，尚无完整结果。可继续运行，或修改配置后重新运行。",
            "error": "任务未完成，请查看「运行日志」中的错误原因，修正后继续或重新运行。",
        }
        return messages.get(state, "任务完成后，将在这里展示输出、过滤统计和下载入口。"), [], 0
    total = task.count_input_rows()
    output = row_count(Path(task.output_dir).glob("*.jsonl"))
    config = task.load_config()
    stats = [["输入", total]]
    clean = Path(task.work_dir) / "data_clean"
    stage_counts = {
        "language": ("语言过滤后", "1_language_filter/output/**/*.jsonl"),
        "quality": ("质量过滤后", "2_quality_filter/*/output/*.jsonl"),
        "dedup": ("去重后", "3_minhash_deduplication/*/4_result/output/*.jsonl"),
    }
    for stage in active_stages(config):
        label, pattern = stage_counts[stage]
        stats.append([label, row_count(clean.glob(pattern))])
    scored = 0
    if "fcd" in config.get("steps", []):
        scored = row_count((Path(task.work_dir) / "fcd" / "annotated").glob("*.jsonl"))
        stats.append([SCORE_LABELS["fcd"], scored])
    if "cdf_gc" in config.get("steps", []):
        folder = Path(task.work_dir) / "cdf_gc/1_gc_data/6_normalized_gc"
        stats.append([SCORE_LABELS["cdf_gc"], row_count(folder.glob("*.jsonl"))])
    if config.get("steps") == ["sample"]:
        scored = total
        stats.append([SCORE_LABELS[score_kind(config)], scored])
    stats.append(["最终输出", output])
    removed = max(total - output, 0)
    retention = f"{output / total:.1%}" if total else "—"
    metrics = [("输入记录", f"{total:,}"), ("最终输出", f"{output:,}"),
               ("减少记录", f"{removed:,}"), ("保留率", retention)]
    summary = '<dl class="result-metrics">' + "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in metrics
    ) + "</dl>"
    if not output:
        summary += "<p>任务已完成，没有记录通过过滤或采样。</p>"
    gc = config.get("gc_params", {})
    sample = config.get("sample", {})
    if "cdf_gc" in config.get("steps", []) and not gc.get("score_only"):
        sample = gc
    if sample and score_kind(config) == "cdf_gc":
        summary += (f'<p>CDF-GC 目标采样率 {sample.get("sample_rate", 0.2):.0%}（按 token 数）。'
                    '上方保留率按输入文档数计算。</p>')
    elif sample and scored:
        summary += (f'<p>采样策略 {escape(str(sample["method"])).upper()} · '
                    f'目标采样率 {sample["sample_rate"]:.0%} · 实际采样率 {output / scored:.1%}'
                    f'（{output:,} / {scored:,} 条已打分记录）</p>')
    return summary, stats, output


SCORE_TITLES = {
    "fcd": "FCD Score", "gc:score": "GC Score",
    "gc:pos_ent": "Normalized POS Entropy", "gc:con_ent": "Normalized Content Word Entropy",
    "gc:dep_ent": "Normalized Dependency Entropy", "gc:avg_dep_height": "Normalized Tree Height",
    "gc:avg_dep_dis": "Normalized Dependency Distance",
}


def plot_scores(task_id, score_type):
    if not task_id:
        raise gr.Error("请先选择任务")
    values = load_scores(Task(task_id), score_type)
    if not values:
        raise gr.Error("该任务没有此类分数，请先运行相应打分步骤")
    try:
        fig = plot_score_distribution(values, SCORE_TITLES[score_type])
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    # Gradio serializes the figure object; pyplot need not retain it globally.
    import matplotlib.pyplot as plt
    plt.close(fig)
    return fig
