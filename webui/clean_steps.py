"""Plan and run the workbench's independent cleaning commands."""

import shutil
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "data_clean"
LANGUAGE_RULES = ("language_match", "language_score")
QUALITY_RULES = ("gopher_repetition", "gopher_quality", "fineweb_quality")
CLEAN_RULES = ("language_filter", *LANGUAGE_RULES, "quality_filter", *QUALITY_RULES, "minhash", "pii")
FILTER_STEPS = {"language": "language_filter", "quality": "quality_filter", "dedup": "minhash"}


def enabled_filters(rules):
    """Return the active exclusion stages in the same order as the audit view."""
    stages = []
    if rules.get("language_filter", True) and any(rules.get(key, True) for key in LANGUAGE_RULES):
        stages.append("language")
    if rules.get("quality_filter", True) and any(rules.get(key, True) for key in QUALITY_RULES):
        stages.append("quality")
    if rules.get("minhash", True):
        stages.append("dedup")
    return stages


def cleaning_steps(config):
    rules = config.get("clean_rules", {})
    steps = [FILTER_STEPS[key] for key in enabled_filters(rules)]
    # With MinHash enabled, redaction shares its final writing pass.
    if rules.get("pii", True) and "minhash" not in steps:
        steps.append("pii")
    return steps


def run_cleaning(task, config, input_dir, output_dir, n_tasks, n_workers, run_script):
    output = Path(output_dir)
    rules = config.get("clean_rules", {})
    languages = config.get("languages", ["zh"])
    steps = cleaning_steps(config)
    if "language_filter" in steps and rules.get("language_match", True) and not languages:
        raise ValueError("请选择至少一种保留语言")

    layout = "raw"
    for step in steps or ["data_clean"]:
        task.set_status("running", step)
        options = []
        if step == "language_filter":
            script, flags = "language_filter.py", LANGUAGE_RULES
            if languages:
                options.extend(["--languages", *languages])
        elif step == "quality_filter":
            script, flags = "quality_filter.py", QUALITY_RULES
        elif step in ("minhash", "pii"):
            script, flags = "minhash.py", ("minhash",)
            if rules.get("pii", True):
                options.append("--pii")
        else:
            # Preserve the original pass-through writer when every rule is off.
            script, flags = "data_cleaning.py", CLEAN_RULES
        if layout != "raw":
            options.extend(["--input_layout", layout])
        options.extend(f"--no-{key.replace('_', '-')}" for key in flags if not rules.get(key, True))
        cmd = [
            "python", str(SCRIPTS / script),
            "--input_path", str(input_dir), "--output_path", str(output),
            "--tasks", str(n_tasks), "--workers", str(n_workers), *options,
        ]
        code = run_script(cmd, task.log_file)
        if code:
            task.set_status("error", step, f"{script} 运行失败，退出码 {code}")
            return False
        if step == "language_filter":
            input_dir, layout = output / "1_language_filter/output", "language"
        elif step == "quality_filter":
            input_dir, layout = output / "2_quality_filter", "quality"
        else:
            return True
        # Only retained groups feed the next stage. An empty result is valid.
        pattern = "*/*.jsonl" if layout == "language" else "*/output/*.jsonl"
        if not any(input_dir.glob(pattern)):
            return True

    # Old tasks and the audit view expect a stable final location even when
    # both MinHash and redaction are disabled. No extra executor is needed.
    for source in input_dir.glob(pattern):
        group = source.parent.name if layout == "language" else source.parent.parent.name
        target = output / "3_minhash_deduplication" / group / "4_result/output"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / source.name)
    return True
