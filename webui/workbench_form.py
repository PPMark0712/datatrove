"""Map named workbench controls to persisted pipeline settings and back."""

from pathlib import Path

import gradio as gr

from task_manager import CLEAN_RULES, sampling_params


def score_kind(config):
    steps = config.get("steps", [])
    if steps == ["sample"]:
        return config["sample"]["score_source"]
    return next((key for key in ("fcd", "cdf_gc") if key in steps), "none")


def config_fields(config):
    """One field order for Gradio inputs, per-task drafts and restored values."""
    fcd = config.get("fcd_params", {})
    gc = config.get("gc_params", {})
    sample = config.get("sample", {})
    rules = {key: config.get("clean_rules", {}).get(key, True) for key in CLEAN_RULES}
    # Before standalone GC scoring, all CDF-GC tasks included token sampling.
    gc_sample = "cdf_gc" in config.get("steps", []) and not gc.get("score_only", False)
    return {
        "clean": "data_clean" in config.get("steps", ["data_clean"]),
        "language_filter": rules.pop("language_filter"),
        "language_match": rules.pop("language_match"),
        "languages": config.get("languages", ["zh", "en"]),
        "score": score_kind(config),
        "freq": fcd.get("freq_scaling_factor", 0.7),
        "wf": fcd.get("w_f", 0.5),
        "noun": fcd.get("noun_weight", 0.7),
        "tokenizer": gc.get("tokenizer_path", ""),
        "ltp": gc.get("ltp_model_path", ""),
        "cuda": gc.get("cuda_visible_devices", "0"),
        "gpu_workers": gc.get("workers_per_gpu", 4),
        "sample": bool(sample) or gc_sample,
        "method": sample.get("method", "cdf"),
        "sample_rate": gc.get("sample_rate", 0.2) if gc_sample else sample.get("sample_rate", 0.2),
        **rules,
        "workers": config.get("workers", 4),
    }


FIELDS = tuple(config_fields({}))
METHODS = [("CDF", "cdf"), ("Hard", "hard"), ("Random", "random")]
MAX_WORKERS = 32
WORKER_HINT = f"最大工作进程数须为 1 到 {MAX_WORKERS} 之间的整数。"


def config_values(task=None):
    return list(config_fields(task.load_config() if task else {}).values())


def active_stages(config):
    return enabled_filters(config_fields(config)) if "data_clean" in config.get("steps", []) else []


def enabled_filters(rules):
    stages = []
    if rules["language_filter"] and (rules["language_match"] or rules["language_score"]):
        stages.append("language")
    if rules["quality_filter"] and any(rules[k] for k in ("gopher_repetition", "gopher_quality", "fineweb_quality")):
        stages.append("quality")
    if rules["minhash"]:
        stages.append("dedup")
    return stages


def config_controls(values, busy=False, sampling=False):
    v = dict(zip(FIELDS, values, strict=True))
    clean = v["clean"] and not sampling
    language = clean and v["language_filter"]
    quality = clean and v["quality_filter"]
    fcd, gc = v["score"] == "fcd", v["score"] == "cdf_gc"
    sample = sampling or v["sample"]
    enabled = {
        "clean": not sampling, "score": not sampling, "workers": True,
        "language_filter": clean, "language_match": language, "language_score": language,
        "languages": language and v["language_match"],
        "quality_filter": clean, "gopher_quality": quality, "gopher_repetition": quality,
        "fineweb_quality": quality, "minhash": clean, "pii": clean,
        "freq": fcd and not sampling, "wf": fcd and not sampling, "noun": fcd and not sampling,
        "tokenizer": gc and not sampling, "ltp": gc and not sampling,
        "cuda": gc and not sampling, "gpu_workers": gc and not sampling,
        "sample": (fcd or gc or sample) and not sampling,
        "method": sample and fcd, "sample_rate": sample and (fcd or gc),
    }
    visibility = {
        "sample": not sampling and (fcd or gc or sample),
        "method": sample and fcd, "sample_rate": sample and (fcd or gc),
    }
    updates = []
    for key in FIELDS:
        update = gr.update(interactive=bool(enabled[key]) and not busy)
        if key in visibility:
            update["visible"] = bool(visibility[key])
        if key == "sample_rate":
            update["label"] = rate_label(v["score"])
        updates.append(update)
    return updates


def rate_label(score):
    return "目标采样率（按 token 数）" if score == "cdf_gc" else "目标采样率（按文档数）"


def form_sections(values, sampling=False):
    v = dict(zip(FIELDS, values, strict=True))
    return {
        "pipeline": not sampling,
        "rules": v["clean"],
        "fcd": v["score"] == "fcd",
        "gc": v["score"] == "cdf_gc",
        "sampling": sampling or v["sample"] or v["score"] != "none",
        "sampler": (sampling or v["sample"]) and v["score"] != "none",
    }


def sample_description(score, method, rate):
    if score == "cdf_gc":
        return "按归一化复杂度分配抽取概率，目标比例按 token 总量计算。"
    if method == "hard":
        return "每个分片优先保留高分文档，数量向下取整。"
    if method == "random":
        return "在每个分片中随机抽取文档，数量向下取整。"
    text = "优先保留部分高分文档，其余按分数分布抽取，实际数量会波动。"
    if rate and rate > 0.5:
        text += "概率采样部分的比例上限为 50%。"
    return text


def config_error(v):
    if not v["clean"] and v["score"] == "none":
        return "请开启数据清洗或选择一种评分方式。"
    if v["sample"] and v["score"] == "none":
        return "请先选择评分方式，或关闭「评分后立即采样」。"
    if v["clean"] and v["language_filter"] and v["language_match"]:
        if not v["languages"]:
            return "请选择要保留的语言，或关闭目标语言筛选。"
        if v["score"] == "fcd" and v["languages"] != ["en"]:
            return "FCD 适用于英文，请将目标语言设为仅英文。"
        if v["score"] == "cdf_gc" and v["languages"] != ["zh"]:
            return "CDF-GC 适用于中文，请将目标语言设为仅中文。"
    return ""


def config_hint(values, sampling=False):
    v = dict(zip(FIELDS, values, strict=True))
    if not valid_workers(v["workers"]):
        return WORKER_HINT
    if sampling:
        return "仅使用这次采样任务保存的评分副本，原评分任务不受影响。"
    if error := config_error(v):
        return error
    if v["score"] != "none" and not (v["clean"] and v["language_filter"] and v["language_match"]):
        language = "英文" if v["score"] == "fcd" else "中文"
        return f"未按语言筛选，请确认输入为{language}语料。"
    if v["clean"] and not v["pii"] and not enabled_filters(v):
        return "所有清洗规则均已关闭，文档将直接通过。"
    return "修改会暂存在当前会话中，刷新网页后恢复上次运行的配置。"


def validate_gpu(v):
    if not v["gpu_workers"] or v["gpu_workers"] < 1:
        raise gr.Error("每张 GPU 的进程数至少为 1")
    devices = [part.strip() for part in (v["cuda"] or "").split(",")]
    if not all(part.isdecimal() for part in devices) or len(set(devices)) != len(devices):
        raise gr.Error("请填写不重复的 CUDA 设备编号，例如 0 或 0,1")
    v["cuda"] = ",".join(devices)
    if not v["tokenizer"] or not Path(v["tokenizer"]).is_file():
        raise gr.Error("请填写存在的 Tokenizer 文件路径")
    if not v["ltp"] or not Path(v["ltp"]).is_dir():
        raise gr.Error("请填写存在的 LTP 模型目录")
    try:
        import torch
    except ImportError as exc:
        raise gr.Error("当前环境未安装 PyTorch，请先配置 CUDA 和 CDF-GC 依赖") from exc
    if not torch.cuda.is_available():
        raise gr.Error("当前服务器没有可用的 CUDA GPU，请在 GPU 服务器上运行 CDF-GC")


def valid_workers(value):
    return value is not None and 1 <= value <= MAX_WORKERS and int(value) == value


def make_config(*values, previous=None):
    v = dict(zip(FIELDS, values, strict=True))
    workers = v["workers"]
    if not valid_workers(workers):
        raise gr.Error(WORKER_HINT)
    if previous and previous.get("steps") == ["sample"]:
        sample = previous["sample"]
        method = "cdf" if sample["score_source"] == "cdf_gc" else v["method"]
        return {**previous, "workers": int(workers), "rerun": True,
                "sample": sampling_params(sample["score_source"], method, v["sample_rate"])}
    if error := config_error(v):
        raise gr.Error(error)
    steps = ["data_clean"] if v["clean"] else []
    if v["score"] == "cdf_gc":
        validate_gpu(v)
    if v["score"] != "none":
        steps.append(v["score"])
    config = {
        "steps": steps, "languages": v["languages"] or [], "workers": int(workers), "rerun": True,
        "clean_rules": {key: v[key] for key in CLEAN_RULES},
        "fcd_params": {"freq_scaling_factor": v["freq"], "w_f": v["wf"], "noun_weight": v["noun"]},
        "gc_params": {"score_only": not v["sample"], "sample_rate": v["sample_rate"], "language": "zh",
                      "tokenizer_path": v["tokenizer"], "ltp_model_path": v["ltp"],
                      "cuda_visible_devices": v["cuda"], "workers_per_gpu": int(v["gpu_workers"] or 4)},
    }
    if v["sample"] and v["score"] == "fcd":
        config["sample"] = sampling_params("fcd", v["method"], v["sample_rate"])
    return config


def sampling_controls():
    with gr.Row(elem_classes="sample-controls"):
        method = gr.Radio(METHODS, value="cdf", label="采样策略", min_width=245)
        rate = gr.Slider(0.01, 1, value=0.2, step=0.01, label=rate_label("fcd"), min_width=220)
    note = gr.Markdown(sample_description("fcd", "cdf", 0.2), elem_classes="helper")
    return method, rate, note


def worker_button(label, delta):
    button = gr.Button(label, scale=0, min_width=36, elem_classes="worker-arrow")
    # Use the same input event as typing, including for rapid clicks and per-task drafts.
    button.click(fn=None, js=f"""() => {{
        const input = document.querySelector('#worker-count input');
        if (!input || input.disabled || input.readOnly) return;
        input.stepUp({delta});
        input.dispatchEvent(new Event('input', {{ bubbles: true }}));
    }}""")
    return button


class WorkbenchForm:
    """Both initial runs and sampling-only reruns use the same parameter controls."""

    def __init__(self):
        fields, sections = {}, {}

        def switch(name, title, info=None, level="rule", value=True):
            fields[name] = gr.Checkbox(label=title, info=info, value=value,
                                       elem_id=f"switch-{name}", elem_classes=["toggle", level])

        with gr.Column(elem_id="pipeline-form") as sections["pipeline"]:
            switch("clean", "数据清洗", level="section-title")
            with gr.Column(elem_id="clean-rules") as sections["rules"]:
                with gr.Row(elem_classes="rule-row"):
                    with gr.Column(min_width=300, elem_classes="rule-card"):
                        switch("language_filter", "语言过滤", "用 fastText 识别文档语言。", "module")
                        switch("language_match", "目标语言", "仅保留所选语言的文档。")
                        fields["languages"] = gr.CheckboxGroup(
                            [("中文", "zh"), ("英文", "en")], value=["zh", "en"],
                            label="保留语言", show_label=False, elem_id="language-options")
                        switch("language_score", "语言置信度", "移除识别置信度低于 0.65 的文档。")
                    with gr.Column(min_width=300, elem_classes="rule-card"):
                        switch("quality_filter", "质量筛选", "按以下顺序检查文档，记录首个未通过的规则。", "module")
                        switch("gopher_repetition", "Gopher 重复检测", "过滤文内反复出现的段落、行或短语。")
                        switch("gopher_quality", "Gopher 文本质量", "检查词数、平均词长和异常符号占比。")
                        switch("fineweb_quality", "FineWeb 版式质量", "检查短行、重复行和行末标点的分布。")
                with gr.Row(elem_classes="rule-row"):
                    with gr.Column(min_width=300, elem_classes="rule-card"):
                        switch("minhash", "MinHash 去重", "比较文档间的文本片段，移除近似副本。", "module")
                    with gr.Column(min_width=300, elem_classes="rule-card"):
                        switch("pii", "隐私信息替换", "将电子邮箱和公网 IPv4 地址替换为示例值。", "module")
            with gr.Column(elem_id="score-form"):
                gr.HTML('<h3>文档评分</h3><p class="muted">评分后可先查看分布，再按同一批分数多次采样。</p>')
                fields["score"] = gr.Radio(
                    [("不评分", "none"), ("FCD · 英文词汇难度", "fcd"), ("CDF-GC · 中文生成复杂度", "cdf_gc")],
                    value="none", label="评分方式", show_label=False, elem_id="score-choice")
                with gr.Row(visible=False) as sections["fcd"]:
                    fields["freq"] = gr.Slider(0.1, 2, value=0.7, step=0.05, label="词频缩放")
                    fields["wf"] = gr.Slider(0, 1, value=0.5, step=0.05, label="词频权重")
                    fields["noun"] = gr.Slider(0, 1, value=0.7, step=0.05, label="名词权重")
                with gr.Column(visible=False) as sections["gc"]:
                    gr.Markdown("评分需要 CUDA GPU，后续采样可在 CPU 上运行。", elem_classes="helper")
                    with gr.Row():
                        fields["tokenizer"] = gr.Textbox(label="Tokenizer 文件路径", placeholder="/models/tokenizer.json")
                        fields["ltp"] = gr.Textbox(label="LTP 模型目录", placeholder="/models/ltp")
                    with gr.Row():
                        fields["cuda"] = gr.Textbox(label="CUDA 设备", value="0")
                        fields["gpu_workers"] = gr.Number(label="每张 GPU 的进程数", value=4, minimum=1, precision=0)
        with gr.Column(visible=False, elem_classes="sample-config") as sections["sampling"]:
            switch("sample", "评分后立即采样", "关闭时输出全部已评分记录。", level="module", value=False)
            with gr.Column(visible=False) as sections["sampler"]:
                fields["method"], fields["sample_rate"], self.note = sampling_controls()
        with gr.Row(elem_id="worker-field"):
            gr.HTML(f'最大工作进程数 <span class="muted">1–{MAX_WORKERS}</span>', js_on_load="""
                const field = element.closest('#worker-field');
                field.addEventListener('wheel', event => {
                    if (event.target.matches('input:focus')) event.target.blur();
                }, { passive: true });
                // Apply the same bounds to typed numbers before Gradio validates the draft.
                field.addEventListener('input', ({target}) => {
                    if (!target.matches('input[type=number]')) return;
                    if (target.validity.rangeUnderflow) target.value = target.min;
                    if (target.validity.rangeOverflow) target.value = target.max;
                }, true);
            """)
            decrease = worker_button("减少一个工作进程", -1)
            fields["workers"] = gr.Number(value=4, minimum=1, maximum=MAX_WORKERS, step=1, min_width=52,
                                          label="最大工作进程数", show_label=False, elem_id="worker-count")
            increase = worker_button("增加一个工作进程", 1)
        self.feedback = gr.Markdown(config_hint(config_values()), elem_classes="config-feedback", render=False)
        self.inputs = [fields[key] for key in FIELDS]
        self.sections = sections
        self.outputs = [self.feedback, self.note, *sections.values(), decrease, increase, *self.inputs]

    def updates(self, values, busy=False, sampling=False, restore=False):
        controls = config_controls(values, busy, sampling)
        if restore:
            controls = [dict(control, value=value) for value, control in zip(values, controls, strict=True)]
        visibility = form_sections(values, sampling)
        v = dict(zip(FIELDS, values, strict=True))
        return [
            config_hint(values, sampling),
            sample_description(v["score"], v["method"], v["sample_rate"]),
            *(gr.update(visible=visibility[key]) for key in self.sections),
            gr.update(interactive=not busy and v["workers"] != 1),
            gr.update(interactive=not busy and v["workers"] != MAX_WORKERS),
            *controls,
        ]
