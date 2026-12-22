"""Read per-executor progress without traversing shard data or per-rank logs."""

import json
import os
import time
from functools import lru_cache
from pathlib import Path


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


def _steps(config):
    """Top-level work excludes setup, splitting and final output assembly."""
    steps = config.get("steps", [])
    plan = []
    if "data_clean" in steps:
        plan.append("data_clean")
    if "fcd" in steps:
        plan.append("calc_fcd")
        sample = config.get("sample", {})
        if sample.get("method") and sample.get("score_source") == "fcd":
            plan.append("sample")
    if "cdf_gc" in steps:
        plan.append("calc_cdf_gc")
        if not config.get("gc_params", {}).get("score_only"):
            plan.append("sample")
    return ["sample"] if steps == ["sample"] else plan


def _executors(task, step, config):
    """Enumerate just the known executor locations, in execution order for mtime ties."""
    work = Path(task.work_dir)
    if step == "split":
        yield Path(task.split_dir) / "logs", "写入分片", step
    elif step == "data_clean":
        logs = work / "data_clean/logs"
        yield logs / "1_language_filter", "语言过滤", step
        yield logs / "tokenizer_groups", "按分词方式分组", step
        rules = config.get("clean_rules", {})
        output = "MinHash 去重" if rules.get("minhash", True) else "写入清洗结果"
        if rules.get("pii", True):
            output = "MinHash 去重与隐私处理" if rules.get("minhash", True) else "隐私处理"
        quality, dedup = logs / "2_quality_filter", logs / "3_minhash_deduplication"
        groups = {p.name for root in (quality, dedup) for p in root.glob("*") if p.is_dir()}
        for group in sorted(groups):
            lang = {"en": "英文", "zh": "中文", "und": "其他"}.get(group, group)
            suffix = "" if group == "all" else f" · {lang}"
            yield quality / group, "质量筛选" + suffix, step
            for folder, stage in (
                ("1_signatures", "生成 MinHash 签名"),
                ("2_buckets", "匹配 MinHash 分桶"),
                ("3_cluster", "聚类相似文档"),
                ("4_filter", output),
            ):
                yield dedup / group / folder, stage + suffix, step
    elif step == "calc_fcd":
        yield work / "fcd/logs/calc_fcd", "计算词汇难度", step
    elif step in ("calc_cdf_gc", "sample"):
        logs = work / ("cdf_gc" if step == "calc_cdf_gc" else "sample") / "logs"
        sample = config.get("sample", {})
        if step == "calc_cdf_gc":
            for folder, stage in GC_STAGES.items():
                yield logs / folder, stage, step
            if config.get("gc_params", {}).get("score_only"):
                return
        elif sample.get("score_source") != "cdf_gc":
            labels = {"cdf": "CDF 采样", "hard": "高分优先采样", "random": "随机采样"}
            yield logs / "counter", "统计文档数", step
            yield logs, labels.get(sample.get("method"), "抽取文档"), step
            return
        for folder, stage in GC_SAMPLING.items():
            yield logs / folder, stage, "sample"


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
        # Standalone GC resampling overwrites markers even on resume.
        return _count_ranks(folder, total, since)
    stat = folder.stat()
    # Windows can give multiple markers the same timestamp within one clock tick.
    if time.time_ns() - stat.st_mtime_ns < 20_000_000:
        return _count_ranks(folder, total)
    return _completed(folder, total, stat.st_mtime_ns, stat.st_ino)


def task_progress(task, status):
    step = status.get("step", "")
    progress = {"step": step, "stage": "", "done": 0, "total": 0, "index": 0, "count": 0}
    if not step or status.get("status") not in ("running", "stopping", "stopped", "error"):
        return progress
    try:
        config = task.load_config()
        plan = _steps(config)
        progress["count"] = len(plan)
        progress["index"] = plan.index(step) + 1 if step in plan else 0
        latest = None
        for folder, stage, current in _executors(task, step, config):
            path = folder / "executor.json"
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if latest is None or info.st_mtime_ns >= latest[0].st_mtime_ns:
                latest = info, path, stage, current
        if latest:
            info, path, stage, current = latest
            progress.update(step=current, stage=stage, index=plan.index(current) + 1 if current in plan else 0)
            total, skip_completed = _executor_info(path, info.st_mtime_ns, info.st_size)
            progress["total"] = total
            if total:
                since = info.st_mtime_ns if not skip_completed and not config.get("rerun", True) else 0
                progress["done"] = _done(path.parent / "completions", total, since)
    except (OSError, ValueError, TypeError, AttributeError):
        # Workers may still be writing executor.json or have no completions yet.
        pass
    return progress
