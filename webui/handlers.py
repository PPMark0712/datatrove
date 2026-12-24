"""Presentation helpers shared by the dataset and task views."""

from html import escape
from pathlib import Path

import gradio as gr

from workbench_form import active_stages, score_kind
from task_progress import STEP_NAMES, progress_html as progress_html
from record_stats import folder_stats
from sampling import METHODS, SCORES, sampling_folder
from workbench_form import config_controls as config_controls, config_hint as config_hint
from workbench_form import config_values as config_values, make_config as make_config
from task_manager import Task, list_tasks, list_workspace_datasets, load_scores, plot_score_distribution, count_jsonl_rows


STATUS_NAMES = {
    "created": "待配置", "running": "运行中", "stopping": "停止中",
    "completed": "已完成", "error": "失败", "stopped": "已停止", "unknown": "未知",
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
    result = folder_stats(task.output_dir)
    output = result.docs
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
    if config.get("source_task") and score_kind(config) in SCORE_LABELS:
        stats.append([SCORE_LABELS[score_kind(config)], total])
    stats.append(["最终输出", output])
    removed = max(total - output, 0)
    retention = f"{output / total:.1%}" if total else "—"
    before = folder_stats(sampling_folder(task))
    tokens = result.tokens if output else (0 if before.tokens is not None else None)
    volume = ("输出 Token", f"{tokens:,}") if tokens is not None else ("减少文档", f"{removed:,}")
    metrics = [("输入文档", f"{total:,}"), ("输出文档", f"{output:,}"), volume, ("文档保留率", retention)]
    summary = '<dl class="result-metrics">' + "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in metrics
    ) + "</dl>"
    if not output:
        summary += "<p>任务已完成，没有记录通过过滤或采样。</p>"
    gc = config.get("gc_params", {})
    sample = config.get("sample", {})
    if "cdf_gc" in config.get("steps", []) and not gc.get("score_only") and not sample:
        sample = {"unit": "token", "sample_rate": gc.get("sample_rate", 0.2),
                  "method": "hard_cdf", "score_source": "cdf_gc"}
    token_text = f"{tokens:,}" if tokens is not None else "未计算"
    if sample:
        method = sample["method"]
        label = METHODS[method]
        if method != "random":
            label = f'{SCORES[sample.get("score_source", score_kind(config))]} · {label}'
        if method in ("hard", "hard_cdf"):
            label += " · 低分优先" if sample.get("direction") == "low" else " · 高分优先"
        if method == "hard_cdf" and "hard_ratio" in sample:
            label += f'（Hard 份额 {sample["hard_ratio"] * 100:g}%）'
        by_token = sample.get("unit") == "token"
        base, kept = (before.tokens, tokens) if by_token else (before.docs, output)
        actual = f"{kept / base:.1%}" if base and kept is not None else "—"
        unit = " Token 数" if by_token else "文档数"
        summary += (f'<p>{label} · 目标采样率 {sample["sample_rate"] * 100:g}%（按{unit}）'
                    f' · 实际采样率 {actual}</p>')
        token_summary = f"{before.tokens:,} → {token_text}" if before.tokens is not None else "未计算"
        summary += (f'<p class="volume">采样前 → 采样后　文档 {before.docs:,} → {output:,}'
                    f'　·　Token {token_summary}</p>')
    elif tokens is None:
        summary += '<p class="volume">Token 未计算</p>'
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
