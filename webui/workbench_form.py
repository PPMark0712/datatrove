"""Map named workbench controls to persisted pipeline settings and back."""

import os
from pathlib import Path

import gradio as gr

from clean_steps import CLEAN_RULES, enabled_filters
from record_stats import RecordStats, finite
from sampling import METHODS, SCORES, gpu_devices, gpu_selection, sampling_params


MAX_WORKERS = 32
WORKER_HINT = f"最大工作进程数须为 1 到 {MAX_WORKERS} 之间的整数。"
SAMPLE_FIELDS = ("method", "sample_rate", "sample_source", "unit", "direction", "hard_ratio", "seed")


def score_kind(config):
    steps = config.get("steps", [])
    return next((key for key in ("fcd", "cdf_gc") if key in steps),
                config.get("sample", {}).get("score_source", "none"))


def config_fields(config):
    """One field order for Gradio inputs, per-task drafts and restored values."""
    fcd = config.get("fcd_params", {})
    gc = config.get("gc_params", {})
    sample = config.get("sample", {})
    steps = config.get("steps", ["data_clean"])
    score = next((key for key in ("fcd", "cdf_gc") if key in steps), "none")
    rules = {key: config.get("clean_rules", {}).get(key, True) for key in CLEAN_RULES}
    legacy = score == "cdf_gc" and not gc.get("score_only", False) and not sample
    return {
        "clean": "data_clean" in steps,
        "language_filter": rules.pop("language_filter"),
        "language_match": rules.pop("language_match"),
        "languages": config.get("languages", ["zh", "en"]),
        "score": score,
        "freq": fcd.get("freq_scaling_factor", 0.7),
        "wf": fcd.get("w_f", 0.5),
        "noun": fcd.get("noun_weight", 0.7),
        "tokenizer": config.get("tokenizer_path") or gc.get("tokenizer_path") or os.getenv("WEBUI_TOKENIZER", ""),
        "ltp": gc.get("ltp_model_path") or os.getenv("WEBUI_LTP", ""),
        "gpu_count": gc.get("gpu_count", 1),
        "gpu_workers": gc.get("workers_per_gpu", 1),
        "sample": bool(sample) or legacy,
        "method": sample.get("method", "hard_cdf" if legacy else "cdf"),
        "sample_rate": gc.get("sample_rate", 0.2) if legacy else sample.get("sample_rate", 0.2),
        "sample_source": sample.get("score_source", score),
        "unit": sample.get("unit", "token" if legacy else "doc"),
        "direction": sample.get("direction", "high"),
        "hard_ratio": sample.get("hard_ratio", 0.5),
        "seed": sample.get("seed", 42),
        "count_tokens": "count_tokens" in steps,
        **rules,
        "workers": config.get("workers", 4),
    }


FIELDS = tuple(config_fields({}))


def config_values(task=None):
    return list(config_fields(task.load_config() if task else {}).values())


def active_stages(config):
    return enabled_filters(config_fields(config)) if "data_clean" in config.get("steps", []) else []


def score_choices(stats, score="none"):
    choices = [(f"{SCORES[score]} · 本次计算", score)] if score != "none" else []
    choices.extend((f"{SCORES[key]} · 已有分数", key) for key in stats.scores if key != score)
    return choices or [("无需分数 · 仅随机采样", "none")]


def token_required(v, stats):
    return v["score"] == "cdf_gc" and stats.tokens is None


def sampling_updates(v, stats, enabled=True, restore=False):
    choices = score_choices(stats, v.get("score", "none"))
    kind = v["sample_source"]
    if kind not in {key for _, key in choices}:
        kind = choices[0][1]
    method = v["method"] if kind != "none" else "random"
    methods = [(label, key) for key, label in METHODS.items() if key == "random" or kind != "none"]
    units = [("文档数", "doc")]
    if stats.tokens or v["count_tokens"] or v.get("score") == "cdf_gc":
        units.append(("Token 数", "token"))
    unit = v["unit"] if len(units) > 1 else "doc"
    updates = {
        "sample_source": gr.update(choices=choices, value=kind, interactive=enabled and len(choices) > 1),
        "method": gr.update(choices=methods, value=method, interactive=enabled and len(methods) > 1),
        "unit": gr.update(choices=units, value=unit, interactive=enabled and len(units) > 1),
        "direction": gr.update(visible=method in ("hard", "hard_cdf"), interactive=enabled),
        "hard_ratio": gr.update(visible=method == "hard_cdf", interactive=enabled),
        "seed": gr.update(visible=method != "hard", interactive=enabled),
        "sample_rate": gr.update(interactive=enabled),
    }
    if restore:
        for key, update in updates.items():
            update.setdefault("value", v[key])
    return updates


def config_controls(values, busy=False, sampling=False, stats=RecordStats(), restore=False):
    v = dict(zip(FIELDS, values, strict=True))
    clean = v["clean"] and not sampling
    language, quality = clean and v["language_filter"], clean and v["quality_filter"]
    fcd, gc = v["score"] == "fcd", v["score"] == "cdf_gc"
    required = token_required(v, stats)
    enabled = {
        "clean": not sampling, "score": not sampling, "workers": True,
        "language_filter": clean, "language_match": language, "language_score": language,
        "languages": language and v["language_match"],
        "quality_filter": clean, "gopher_quality": quality, "gopher_repetition": quality,
        "fineweb_quality": quality, "minhash": clean, "pii": clean,
        "freq": fcd and not sampling, "wf": fcd and not sampling, "noun": fcd and not sampling,
        "tokenizer": required or v["count_tokens"], "ltp": gc and not sampling,
        "gpu_count": gc and not sampling, "gpu_workers": gc and not sampling,
        "sample": not sampling, "count_tokens": not required,
    }
    controls = {key: gr.update(interactive=bool(active) and not busy) for key, active in enabled.items()}
    controls["sample"]["visible"] = not sampling
    controls["count_tokens"]["info"] = token_hint(stats, required)
    if required:
        controls["count_tokens"]["value"] = True
    controls["tokenizer"]["visible"] = required or v["count_tokens"]
    controls.update(sampling_updates(v, stats, (v["sample"] or sampling) and not busy, restore))
    if restore:
        for key in FIELDS:
            controls[key].setdefault("value", v[key])
    return [controls[key] for key in FIELDS]


def token_hint(stats, required=False):
    if required:
        return "GC 评分需要 Token 数，已自动开启。"
    if stats.tokens is not None:
        return f"已有 {stats.tokens:,} 个 Token。开启后将用指定分词器重新计算。"
    return "统计每篇文档的 Token 数，支持按 Token 预算采样。"


def sample_description(method, unit, token_available):
    text = {
        "hard": "按分数在全部文档中排序，优先保留高分或低分文档。",
        "random": "从全部文档中随机抽取，无需分数。",
        "cdf": "按分数的累计分布加权抽取，分数越高，入选机会越大。",
        "hard_cdf": "先按指定方向选取 Hard 份额，再对剩余文档做 CDF 采样。",
    }[method]
    if not token_available:
        return text + " 开启 Token 计数后可按 Token 数采样。"
    return text + (" 按整篇文档抽取，不超过 Token 预算。" if unit == "token" else "")


def config_error(v):
    if not (v["clean"] or v["score"] != "none" or v["count_tokens"] or v["sample"]):
        return "请至少选择一个处理步骤。"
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
        return "仅使用此任务保存的文档副本，原任务不受影响。"
    if error := config_error(v):
        return error
    if v["score"] != "none" and not (v["clean"] and v["language_filter"] and v["language_match"]):
        language = "英文" if v["score"] == "fcd" else "中文"
        return f"未按语言筛选，请确认输入为{language}语料。"
    if v["clean"] and not v["pii"] and not enabled_filters(v):
        return "所有清洗规则均已关闭，文档将直接通过。"
    return "修改会暂存在当前会话中，刷新网页后恢复上次运行的配置。"


def validate_gpu(v):
    workers = v["gpu_workers"]
    if not valid_workers(workers):
        raise gr.Error(f"每张 GPU 的进程数须为 1 到 {MAX_WORKERS} 之间的整数")
    devices = gpu_selection(v["gpu_count"])
    if not v["ltp"] or not Path(v["ltp"]).is_dir():
        raise gr.Error("请填写存在的 LTP 模型目录")
    try:
        import torch
    except ImportError as exc:
        raise gr.Error("当前环境未安装 PyTorch，请先配置 CUDA 和 CDF-GC 依赖") from exc
    physical = [int(i) for i in devices.split(",") if i.isdecimal()]
    required = int(v["gpu_count"])
    if physical and "CUDA_VISIBLE_DEVICES" not in os.environ:
        required = max(required, max(physical) + 1)
    if not torch.cuda.is_available() or torch.cuda.device_count() < required:
        raise gr.Error("服务器当前可用的 GPU 不足，请检查部署配置或减少 GPU 并行数")


def valid_workers(value):
    return finite(value) and 1 <= value <= MAX_WORKERS and int(value) == value


def make_config(*values, previous=None, stats=RecordStats()):
    v = dict(zip(FIELDS, values, strict=True))
    if not valid_workers(v["workers"]):
        raise gr.Error(WORKER_HINT)
    child = previous and previous.get("source_task")
    if child:
        v.update(clean=False, score="none", sample=True)
    if error := config_error(v):
        raise gr.Error(error)
    steps = ["data_clean"] if v["clean"] else []
    if v["count_tokens"] or token_required(v, stats):
        if not v["tokenizer"] or not Path(v["tokenizer"]).is_file():
            raise gr.Error("请填写存在的 Tokenizer 文件路径")
        steps.append("count_tokens")
    if v["score"] == "cdf_gc":
        validate_gpu(v)
    if v["score"] != "none":
        steps.append(v["score"])
    config = {
        "steps": steps, "workers": int(v["workers"]), "rerun": True,
        "tokenizer_path": v["tokenizer"],
    }
    if child:
        config.update(source_task=child, snapshot_score=previous.get("snapshot_score", score_kind(previous)))
    else:
        config.update(
            languages=v["languages"] or [],
            clean_rules={key: v[key] for key in CLEAN_RULES},
            fcd_params={"freq_scaling_factor": v["freq"], "w_f": v["wf"], "noun_weight": v["noun"]},
            gc_params={"score_only": True, "language": "zh", "tokenizer_path": v["tokenizer"],
                       "ltp_model_path": v["ltp"], "gpu_count": int(v["gpu_count"] or 1),
                       "workers_per_gpu": int(v["gpu_workers"] or 1)},
        )
    if v["sample"]:
        kind = v["sample_source"]
        if kind == "none" and v["score"] != "none":
            kind = v["score"]
        if kind != "none" and kind != v["score"] and kind not in stats.scores:
            raise ValueError("采样依据不在当前输入中，请重新选择")
        if v["unit"] == "token" and not stats.tokens and "count_tokens" not in steps:
            raise ValueError("按 Token 采样需要开启计数或提供完整的计数结果")
        config["sample"] = sampling_params(kind, v["method"], v["sample_rate"], v["unit"],
                                            v["direction"], v["hard_ratio"], v["seed"])
        steps.append("sample")
    return config


def sampling_controls(fields):
    with gr.Row(elem_classes="sample-controls"):
        fields["sample_source"] = gr.Dropdown(label="采样依据", choices=[("无需分数 · 仅随机采样", "none")],
                                               value="none", filterable=False, min_width=190, scale=2)
        fields["unit"] = gr.Radio([("文档数", "doc")], value="doc", label="采样单位", min_width=205, scale=2)
        fields["sample_rate"] = gr.Number(label="采样率（0.2 即 20%）", value=0.2, min_width=145, scale=1)
    with gr.Row(elem_classes="sample-controls"):
        fields["method"] = gr.Radio([(name, key) for key, name in METHODS.items()],
                                    value="cdf", label="采样策略", min_width=310, scale=3)
        fields["direction"] = gr.Radio([("高分优先", "high"), ("低分优先", "low")],
                                       value="high", label="Hard 方向", min_width=205, scale=2)
        fields["hard_ratio"] = gr.Number(label="Hard 份额（0–1）", value=0.5, min_width=135)
        fields["seed"] = gr.Number(label="随机种子", value=42, precision=0, min_width=120)
    return gr.Markdown(elem_classes="helper")


class ResultSampler:
    """Choose an existing task and keep its score files paired with its own input."""

    def __init__(self):
        self.source = gr.Dropdown(label="来源任务", choices=[], value=None, filterable=False, elem_id="sample-task")
        self.heading = gr.HTML()
        self.count = gr.Checkbox(label="Token 计数", value=False, elem_classes=["toggle", "module"])
        self.tokenizer = gr.Textbox(label="Tokenizer 文件路径", visible=False, placeholder="/models/tokenizer.json")
        fields = {}
        self.note = sampling_controls(fields)
        self.params = [fields[key] for key in SAMPLE_FIELDS]
        self.inputs = [*self.params, self.count, self.tokenizer]
        self.outputs = [self.heading, self.note, *self.inputs]

    def updates(self, stats, config, values=None):
        restore = values is None
        if restore:
            v = config_fields(config)
            selected = score_kind(config)
            if selected not in stats.scores:
                selected = stats.scores[0] if stats.scores else "none"
            v.update(score="none", sample_source=selected, count_tokens=False, sample_rate=0.2,
                     method="cdf" if stats.scores else "random", direction="high", seed=42, hard_ratio=0.5,
                     unit="token" if selected == "cdf_gc" and stats.tokens else "doc")
        else:
            v = dict(zip((*SAMPLE_FIELDS, "count_tokens", "tokenizer"), values, strict=True))
        updates = sampling_updates(v, stats, restore=restore)
        heading = f"使用采样前的 {stats.docs:,} 篇文档，独立保存结果。" if stats.docs else "来源任务没有可用的文档。"
        note = sample_description(updates["method"]["value"], updates["unit"]["value"],
                                  len(updates["unit"]["choices"]) > 1)
        return [
            f'<p class="muted">{heading}</p>', note, *(updates[key] for key in SAMPLE_FIELDS),
            gr.update(value=False, info=token_hint(stats)) if restore else gr.skip(),
            gr.update(visible=v["count_tokens"], **({"value": v["tokenizer"]} if restore else {})),
        ]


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
                    fields["ltp"] = gr.Textbox(label="LTP 模型目录", placeholder="/models/ltp")
                    limit = len(gpu_devices())
                    with gr.Row():
                        fields["gpu_count"] = gr.Number(label=f"GPU 并行数（已分配 {limit} 张）", value=1,
                                                        minimum=1, maximum=max(1, limit), precision=0)
                        fields["gpu_workers"] = gr.Number(label="每张 GPU 的进程数", value=1, minimum=1, precision=0)
        with gr.Column(elem_classes="sample-config"):
            switch("count_tokens", "Token 计数", token_hint(RecordStats()), "module", False)
            fields["tokenizer"] = gr.Textbox(label="Tokenizer 文件路径", visible=False, placeholder="/models/tokenizer.json")
        with gr.Column(elem_classes="sample-config"):
            switch("sample", "数据采样", "开启后只输出抽取的文档。也可先查看全部结果，再单独采样。", "module", False)
            with gr.Column(visible=False, elem_id="run-sampler") as sections["sampler"]:
                self.note = sampling_controls(fields)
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

    def updates(self, values, busy=False, sampling=False, restore=False, stats=RecordStats()):
        controls = config_controls(values, busy, sampling, stats, restore)
        v = dict(zip(FIELDS, values, strict=True))
        visibility = {
            "pipeline": not sampling, "rules": v["clean"], "fcd": v["score"] == "fcd",
            "gc": v["score"] == "cdf_gc", "sampler": sampling or v["sample"],
        }
        state = dict(zip(FIELDS, controls, strict=True))
        return [
            config_hint(values, sampling),
            sample_description(state["method"]["value"], state["unit"]["value"],
                               len(state["unit"]["choices"]) > 1),
            *(gr.update(visible=visibility[key]) for key in self.sections),
            gr.update(interactive=not busy and v["workers"] != 1),
            gr.update(interactive=not busy and v["workers"] != MAX_WORKERS),
            *controls,
        ]
