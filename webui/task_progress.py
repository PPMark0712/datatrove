"""Read per-executor progress without traversing shard data or per-rank logs."""

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from pathlib import Path

if __package__:
    from .clean_steps import cleaning_steps
else:
    from clean_steps import cleaning_steps


STEP_NAMES = {
    "split": "输入分片", "data_clean": "数据清洗", "language_filter": "语言过滤",
    "quality_filter": "质量筛选", "minhash": "MinHash 去重", "pii": "隐私处理",
    "count_tokens": "Token 计数", "calc_fcd": "FCD 评分", "calc_cdf_gc": "CDF-GC 评分",
    "sample": "采样", "merge_output": "整理结果",
}
GC_STAGES = {
    "gc/dependency_parsing": "依存句法分析",
    "gc/part_of_speech_predicting": "词性标注",
    "gc/gc_calculator": "计算生成复杂度",
    "gc/normalize": "归一化分数",
    "gc/annotate": "写入分数",
}
GC_SAMPLING = {
    "sampling/probability_calculator": "计算采样概率",
    "sampling/sample_result": "按 token 预算采样",
}
MINHASH_STAGES = {
    "1_signatures": "生成 MinHash 签名",
    "2_buckets": "匹配 MinHash 分桶",
    "3_cluster": "聚类相似文档",
    "4_filter": "移除重复文档",
}


def _steps(config):
    """Only requested operations receive a segment. Preparation and export are ancillary."""
    steps = config.get("steps", [])
    plan = cleaning_steps(config) if "data_clean" in steps else []
    if "count_tokens" in steps:
        plan.append("count_tokens")
    if "fcd" in steps:
        plan.append("calc_fcd")
    if "cdf_gc" in steps:
        plan.append("calc_cdf_gc")
    # Older runs kept sampling inside a scoring command.
    legacy_gc = "cdf_gc" in steps and not config.get("gc_params", {}).get("score_only")
    legacy_fcd = "fcd" in steps and config.get("sample", {}).get("method")
    if "sample" in steps or legacy_gc or legacy_fcd:
        plan.append("sample")
    return plan


@dataclass(frozen=True)
class Executor:
    """An executor covers [start, start + weight] within its parent operation."""

    folder: Path
    label: str
    step: str
    start: float = 0
    weight: float = 1


def _clean_executors(root, step, config):
    logs = root / "logs"
    active = cleaning_steps(config)
    if step in ("data_clean", "language_filter"):
        yield Executor(logs / "1_language_filter", "识别语言与置信度", "language_filter")
    for current in active:
        if current == "language_filter" or step not in ("data_clean", current):
            continue
        quality = current == "quality_filter"
        if quality:
            stage, operations = "2_quality_filter", {"": "质量筛选"}
        else:
            stage = "3_minhash_deduplication"
            operations = MINHASH_STAGES if current == "minhash" else {"4_filter": "隐私处理"}
            if current == "minhash" and config.get("clean_rules", {}).get("pii", True):
                operations = {**operations, "4_filter": "移除重复文档与隐私处理"}

        # Reserve one pass for tokenizer grouping when no language labels exist.
        # All language groups are known by the time the first group starts.
        start = 0
        if not quality and "quality_filter" in active:
            parents = [p.parent for p in (root / "2_quality_filter").glob("*/output") if any(p.glob("*.jsonl"))]
        elif "language_filter" in active:
            parents = (root / "1_language_filter/output").glob("*")
        elif current == "pii":
            parents = []
        else:
            start = 1 / (1 + len(operations))
            yield Executor(logs / "tokenizer_groups", "按分词方式分组", current, 0, start)
            parents = (root / "tokenizer_groups/output").glob("*")

        groups = {p.name for p in parents if p.is_dir()}
        groups.update(p.name for p in (logs / stage).glob("*") if p.is_dir())
        if not groups:
            continue
        weight = (1 - start) / (len(groups) * len(operations))
        for group in sorted(groups):
            lang = {"en": "英文", "zh": "中文", "und": "其他"}.get(group, group)
            suffix = "" if group == "all" else f" · {lang}"
            for folder, label in operations.items():
                yield Executor(logs / stage / group / folder, label + suffix, current, start, weight)
                start += weight

    if step == "data_clean" and "minhash" not in active and "pii" not in active:
        for folder in (logs / "3_minhash_deduplication").glob("*/4_filter"):
            yield Executor(folder, "写入清洗结果", active[-1] if active else step)


def _executors(task, step, config):
    """Enumerate known executor locations in execution order for mtime ties."""
    work = Path(task.work_dir)
    if step == "split":
        yield Executor(Path(task.split_dir) / "logs", "写入分片", step)
    elif step in ("data_clean", "language_filter", "quality_filter", "minhash", "pii"):
        yield from _clean_executors(work / "data_clean", step, config)
    elif step == "count_tokens":
        yield Executor(work / "tokens/logs/count_tokens", "统计文档长度", step)
    elif step == "calc_fcd":
        yield Executor(work / "fcd/logs/calc_fcd", "计算词汇难度", step)
    elif step in ("calc_cdf_gc", "sample"):
        logs = work / ("cdf_gc" if step == "calc_cdf_gc" else "sample") / "logs"
        sample = config.get("sample", {})
        if step == "calc_cdf_gc":
            for index, (folder, label) in enumerate(GC_STAGES.items()):
                yield Executor(logs / folder, label, step, index / len(GC_STAGES), 1 / len(GC_STAGES))
            if config.get("gc_params", {}).get("score_only"):
                return
        else:
            low = sample.get("direction") == "low"
            labels = {
                "cdf": "CDF 采样", "hard": "低分优先采样" if low else "高分优先采样",
                "hard_cdf": "Hard + CDF 采样", "random": "随机采样",
            }
            counter = (logs / "counter/executor.json").is_file()
            if counter:
                yield Executor(logs / "counter", "建立采样索引", step, 0, 0.5)
            start = 0.5 if counter else 0
            yield Executor(logs, labels.get(sample.get("method"), "抽取文档"), step, start, 1 - start)
        # GC-only legacy CPU sampling used two executors.
        for index, (folder, label) in enumerate(GC_SAMPLING.items()):
            yield Executor(logs / folder, label, "sample", index / len(GC_SAMPLING), 1 / len(GC_SAMPLING))


@lru_cache(maxsize=64)
def _executor_info(path, modified, size):
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    total = config.get("tasks", config.get("world_size", 0))
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        total = 0
    return total, config.get("skip_completed", True)


def _count_ranks(folder, total, since=0):
    done = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            rank = int(entry.name)
            if rank >= total or entry.name != f"{rank:05d}" or not entry.is_file(follow_symlinks=False):
                continue
            if not since or entry.stat().st_mtime_ns >= since:
                done += 1
    return done


@lru_cache(maxsize=64)
def _completed(folder, total, modified, inode):
    # New completion markers change the directory mtime. Idle polls need only a stat.
    return _count_ranks(folder, total)


def _done(folder, total, since):
    if since:
        # Sampling overwrites markers even on resume.
        return _count_ranks(folder, total, since)
    stat = folder.stat()
    # Windows can give multiple markers the same timestamp within one clock tick.
    if time.time_ns() - stat.st_mtime_ns < 20_000_000:
        return _count_ranks(folder, total)
    return _completed(folder, total, stat.st_mtime_ns, stat.st_ino)


def task_progress(task, status):
    step = status.get("step", "")
    progress = {"step": step, "stage": "", "done": 0, "total": 0, "index": 0, "count": 0, "fraction": 0}
    if not step or status.get("status") not in ("running", "stopping", "stopped", "error"):
        return progress
    try:
        config = task.load_config()
        plan = _steps(config)
        progress["count"] = len(plan)
        progress["index"] = plan.index(step) + 1 if step in plan else 0
        latest = None
        # Resumed samplers rebuild both the index and the selected rows.
        # Do not show the previous run's final pass before its new index starts.
        resume = step == "sample" and not config.get("rerun", True)
        earliest = Path(task.config_file).stat().st_mtime_ns if resume else 0
        for executor in _executors(task, step, config):
            path = executor.folder / "executor.json"
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if info.st_mtime_ns < earliest:
                continue
            if latest is None or info.st_mtime_ns >= latest[0].st_mtime_ns:
                latest = info, path, executor
        if latest:
            info, path, executor = latest
            current = executor.step
            progress.update(
                step=current, stage=executor.label, fraction=executor.start,
                index=plan.index(current) + 1 if current in plan else 0,
            )
            total, skip_completed = _executor_info(path, info.st_mtime_ns, info.st_size)
            progress["total"] = total
            if total:
                since = info.st_mtime_ns if not skip_completed and not config.get("rerun", True) else 0
                done = _done(path.parent / "completions", total, since)
                progress.update(done=done, fraction=min(1, executor.start + executor.weight * done / total))
    except (OSError, ValueError, TypeError, AttributeError):
        # Workers may still be writing executor.json or have no completions yet.
        pass
    return progress


def progress_html(progress):
    """A segmented overall meter and a separate counter for the active executor."""
    step = STEP_NAMES.get(progress["step"], "准备任务")
    index, count = progress["index"], progress["count"]
    done, total = progress["done"], progress["total"]
    overall = ""
    if index and count:
        fraction = progress.get("fraction", done / total if total else 0)
        percent = round((index - 1 + fraction) * 100 / count, 2)
        segments = []
        for position in range(1, count + 1):
            fill = fraction if position == index else int(position < index)
            segments.append(f'<span><i style="width:{fill * 100:.3f}%"></i></span>')
        overall = (
            '<div class="progress-caption phase-caption">'
            f'<span>第 {index} / {count} 阶段 · {step}</span><span>总进度 {int(percent)}%</span></div>'
            f'<div class="phase-segments" role="progressbar" aria-label="总进度" aria-valuenow="{percent:.2f}">'
            + "".join(segments) + "</div>"
        )
    caption = escape(progress["stage"] or ("准备子任务" if overall else step))
    counter = f"已完成 {done:,} / {total:,} 个子任务" if total else ""
    attrs = f'max="{total}" value="{done}"' if total else ""
    return (
        f'<div class="task-progress">{overall}<div class="progress-caption">'
        f'<span>{caption}</span><span>{counter}</span></div>'
        f'<progress aria-label="{caption}" {attrs}></progress></div>'
    )


PROGRESS_CSS = """
.task-progress .phase-caption { font-weight: 550; color: var(--ink); }
.task-progress .phase-caption span:last-child { color: var(--accent); }
.phase-segments { display: flex; gap: 4px; margin-bottom: 7px; }
.phase-segments > span { flex: 1; background: var(--line); border-radius: 6px; overflow: hidden; }
.phase-segments i { display: block; height: 6px; background: var(--ring); border-radius: 6px; }
.phase-segments ~ progress { height: 3px; opacity: .76; }
"""
