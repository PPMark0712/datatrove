"""Locate exclusions only; never mix intermediates or sampled-out records in."""

from pathlib import Path


STAGES = {"language": "语言过滤", "quality": "质量过滤", "dedup": "MinHash 去重"}
REASONS = {
    "other_language": "非目标语言", "low_language_score": "语言置信度不足",
    "language_or_confidence": "非目标语言或语言置信度不足（旧记录未区分）",
    "minhash_duplicate": "MinHash 判定为重复文档",
    "gopher_short_doc": "文档词数不足", "gopher_long_doc": "文档词数过多",
    "gopher_below_avg_threshold": "平均词长过短", "gopher_above_avg_threshold": "平均词长过长",
    "gopher_below_alpha_threshold": "字母或汉字词比例不足", "gopher_enough_stop_words": "停用词数量不足",
    "gopher_too_many_hashes": "井号比例过高", "gopher_too_many_ellipsis": "省略号比例过高",
    "gopher_too_many_bullets": "项目符号行过多", "gopher_too_many_end_ellipsis": "省略号结尾行过多",
    "dup_para_frac": "重复段落比例过高", "dup_para_char_frac": "重复段落字符比例过高",
    "dup_line_frac": "重复行比例过高", "dup_line_char_frac": "重复行字符比例过高 · Gopher",
    "top_n_gram": "高频 n-gram 比例过高", "duplicated_n_grams": "重复 n-gram 比例过高",
    **{f"top_{n}_gram": f"高频 {n}-gram 比例过高" for n in range(2, 5)},
    **{f"duplicated_{n}_n_grams": f"重复 {n}-gram 比例过高" for n in range(5, 11)},
    "line_punct_ratio": "行末标点比例不足", "short_line_ratio": "短行比例过高",
    "char_dup_ratio": "重复行字符比例过高 · FineWeb", "list_ratio": "换行与词数比过高", "empty": "空文本",
}


def exclusion_source(work_dir, stage):
    root = Path(work_dir) / "data_clean"
    patterns = {
        "language": "1_language_filter/removed/**/*.jsonl",
        "quality": "2_quality_filter/*/removed/**/*.jsonl",
        "dedup": "3_minhash_deduplication/*/4_result/removed/**/*.jsonl",
    }
    if stage not in patterns:
        raise ValueError("未知清洗阶段")
    return {"files": [str(p) for p in sorted(root.glob(patterns[stage]))], "audit": stage}


def audit_metadata(item, path, stage):
    metadata = dict(item.get("metadata") or {})
    # Some exports expand metadata into top-level fields.
    reason = metadata.get("filter_reason") or item.get("filter_reason")
    if not isinstance(reason, str) or not reason:
        parts = Path(path).parts
        if stage == "language":
            reason = "low_language_score" if "2_below_language_score_threshold" in parts else "language_or_confidence"
        elif stage == "dedup":
            reason = "minhash_duplicate"
        else:
            reason = Path(path).parent.name
        metadata["filter_reason_source"] = "inferred_from_exclusion_directory"
    metadata["filter_reason"] = reason
    metadata["cleaning_stage"] = STAGES[stage]
    metadata["filter_reason_description"] = REASONS.get(reason, reason)
    return metadata
