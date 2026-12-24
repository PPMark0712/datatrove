"""Shared sampling contract for a new pipeline and an independent sample."""

import os
from pathlib import Path

if __package__:
    from .record_stats import finite, folder_stats
else:
    from record_stats import finite, folder_stats


SCORES = {"fcd": "FCD", "cdf_gc": "CDF-GC", "none": "无评分"}
METHODS = {"random": "随机", "hard": "Hard", "cdf": "CDF", "hard_cdf": "Hard + CDF"}


def sampling_params(kind, method, sample_rate, unit=None, direction="high", hard_ratio=0.5, seed=42):
    if kind not in SCORES or method not in METHODS or (kind == "none" and method != "random"):
        raise ValueError("请选择可用的分数，或使用随机采样")
    if not finite(sample_rate) or not 0 < sample_rate <= 1:
        raise ValueError("采样率须大于 0 且不超过 1")
    if unit is None:
        unit = "token" if kind == "cdf_gc" else "doc"
    if unit not in ("doc", "token"):
        raise ValueError("请选择文档或 Token 作为采样单位")
    if method not in ("hard", "hard_cdf"):
        direction = "high"
    if method != "hard_cdf":
        hard_ratio = 0.5
    if method == "hard":
        seed = 42
    if direction not in ("high", "low"):
        raise ValueError("请选择高分优先或低分优先")
    if not finite(hard_ratio) or not 0 <= hard_ratio <= 1:
        raise ValueError("Hard 份额须在 0 到 1 之间")
    if not finite(seed) or not 0 <= seed <= 2**32 - 1 or int(seed) != seed:
        raise ValueError("随机种子须为 0 到 4294967295 之间的整数")
    return {
        "method": method, "sample_rate": sample_rate, "score_source": kind, "unit": unit,
        "direction": direction,
        "hard_ratio": hard_ratio, "seed": int(seed),
    }


def validated_sample(sample):
    return sampling_params(sample["score_source"], sample["method"], sample["sample_rate"],
                           sample.get("unit"), sample.get("direction", "high"),
                           sample.get("hard_ratio", 0.5), sample.get("seed", 42))


def gpu_devices():
    """A task may only use a prefix of the list granted by the deployment."""
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    allowed = os.getenv("WEBUI_CUDA", visible if visible is not None else "0")
    ids = [item.strip() for item in allowed.split(",")]
    unique = {int(i) if i.isdecimal() else i for i in ids}
    if len(unique) != len(ids) or not all(i.isdecimal() or i.startswith(("GPU-", "MIG-")) for i in ids):
        return ()
    if visible is not None:
        granted = {i.strip() for i in visible.split(",")}
        ids = [i for i in ids if i in granted]
    return tuple(ids)


def gpu_selection(count):
    devices = gpu_devices()
    if not devices:
        raise ValueError("部署时未分配可用的 GPU")
    if not finite(count) or int(count) != count or not 1 <= count <= len(devices):
        raise ValueError(f"GPU 并行数须为 1 到 {len(devices)} 之间的整数")
    return ",".join(devices[:int(count)])


def sampling_folder(task):
    """Pick the exact population just before sampling, never a filtered child output."""
    config = task.load_config()
    steps = config.get("steps", [])
    work = Path(task.work_dir)
    for kind in ("cdf_gc", "fcd"):
        if kind in steps:
            return work / kind / "annotated"
    if "count_tokens" in steps:
        return work / "tokens/annotated"
    if "data_clean" in steps:
        return work / "data_clean/final"
    split = Path(task.split_dir) / "result"
    return split if any(split.glob("*.jsonl")) else Path(task.input_dir)


def score_folder(task, kind):
    if kind == "none":
        return None
    config = task.load_config()
    if kind in config.get("steps", []):
        suffix = "fcd_score" if kind == "fcd" else "1_gc_data/6_normalized_gc"
        return Path(task.work_dir) / kind / suffix
    if config.get("snapshot_score", config.get("sample", {}).get("score_source")) == kind:
        if Path(task.score_dir).is_dir():
            return Path(task.score_dir)
    return None


def source_stats(task):
    stats = folder_stats(sampling_folder(task))
    scores = []
    for kind in stats.scores:
        folder = score_folder(task, kind)
        if folder is not None:
            suffix = ".json" if kind == "fcd" else ".jsonl"
            names = {f.name for f in sampling_folder(task).glob("*.jsonl")}
            expected = {f"{rank:05d}{suffix}" for rank in range(len(names))}
            if kind == "cdf_gc" and names != expected:
                continue
            if {p.name for p in folder.glob(f"*{suffix}")} != expected:
                continue
        scores.append(kind)
    return stats._replace(scores=tuple(scores))
