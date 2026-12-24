# CDF-GC 中文生成复杂度

GC（Generative Complexity）综合词汇和句法指标，为中文文档计算生成复杂度。评分、Token 计数与采样可以分别执行。

## 在工作台运行

1. 导入中文 JSONL，创建任务，选择 CDF-GC 评分。填写服务器上的 LTP 模型目录，按部署分配的 GPU 数量设置并行数。
2. 如果每篇文档已有有效的 `token_count`，评分可复用计数。缺少计数时，工作台会自动开启 Token 计数，需要提供服务器可读的 `tokenizer.json`。
3. 如需先检查分布，暂时关闭采样。评分完成后，在「结果与分析」中预览文档、查看 GC 分布并创建独立采样任务。每次采样保存自己的文档和分数副本。
4. 如已确定采样方案，可在同一任务中启用采样，选择本轮计算的 GC 分数，指定策略、采样单位与比例。任务保留采样前的完整评分，可再次创建采样任务。

## 原理

### GC 指标

GC (Generative Complexity) 由 5 个分量组成，分别从词汇多样性和句法复杂度两个维度衡量文本。

| 分量 | 维度 | 计算方式 |
|------|------|----------|
| `pos_ent` | 词汇侧 | 词性标签的信息熵 |
| `con_ent` | 词汇侧 | 实词（名词/动词/形容词/副词）的分布熵 |
| `dep_ent` | 句法侧 | 依存关系标签的信息熵 |
| `avg_dep_height` | 句法侧 | 依存树平均高度 |
| `avg_dep_dis` | 句法侧 | 平均依存距离（词与其 head 的位置差绝对值） |

5 个分量经全局 min-max 归一化后，等权平均得到最终 GC 分数。

### 采样策略

| 策略 | 文档的选择方式 |
|---|---|
| 随机 | 按随机顺序选择文档，无需分数 |
| Hard | 按分数从高到低或从低到高依次选择 |
| CDF | 根据经验累积分布加权抽取，采用无放回采样，同分文档权重相同 |
| Hard + CDF | 先按 Hard 选择指定份额，再将剩余预算分配给 CDF |

目标预算等于总量乘以采样率后向下取整。使用 `doc` 时总量按文档数计算。使用 `token` 时总量按所有文档的 Token 数计算，采样保留整篇文档，遇到超出剩余预算的长文档会继续检查后续文档。实际 Token 数可能略低于预算，文档保留比例也可能与 Token 采样率不同。

## GC 评分步骤

1. **依存句法分析**使用 GPU 上的 LTP 预测中文句法结构。
2. **词性标注**使用 CPU 上的 jieba 统计词性与实词，同时复用或计算每篇文档的 Token 数。
3. **指标计算**分别计算词汇与句法指标，按分片和行序合并。
4. **归一化与标注**在全部评分文档上归一化指标，将原始分量、归一化分量、综合分数和 Token 数写回文档元数据。

## 命令行示例

在仓库根目录执行。GC 评分需要 CUDA 版 PyTorch 和 [LTP/small](https://huggingface.co/LTP/small) 模型。独立 Token 计数和采样只用 CPU。以下示例假设 `/data/zh` 含 8 个 JSONL 文件，每个文件对应一个分片。

### 1. 独立统计 Token

```bash
python scripts/calc_score/count_tokens.py \
    --input_path /data/zh --output_path /runs/zh_tokens \
    --tasks 8 --workers 4 --tokenizer_path /models/tokenizer.json
```

输入的每个 JSON 对象都要有非空的 `text` 字符串。空行会被跳过。`annotated/` 保留原始文件名、文档字段与行序，并在 `metadata.token_count` 写入计数。`token_count/00000.json` 等文件按执行分片保存整数数组，包括空分片的 `[]`。如果输入已含完整计数，可以跳过此步。

### 2. 计算 GC 分数

```bash
CUDA_VISIBLE_DEVICES=2,5 python scripts/calc_score/calc_gc.py \
    --input_path /runs/zh_tokens/annotated --output_path /runs/zh_gc \
    --tasks 8 --workers 4 --gpu_count 2 --workers_per_gpu 2 \
    --ltp_model_path /models/LTP/small --reuse_tokens
```

`--reuse_tokens` 要求每条文档提供非负整数 `token_count`，可以放在 `metadata` 内或顶层。也可直接传入原始语料 `--input_path /data/zh`，把 `--reuse_tokens` 换为 `--tokenizer_path /models/tokenizer.json`，让 GC 评分时完成计数。

`calc_gc.py` 始终输出全部已评分文档，也接受兼容参数 `--score-only`。`annotated/` 中的文档元数据包含 `token_count`、`org_gc`、`normalized_gc` 和 `gc_score`。`1_gc_data/6_normalized_gc/` 单独保存按分片和行序对齐的 GC 分量。

### 3. 复用评分采样

以下示例将总 Token 数的 20% 作为预算，其中 40% 优先保留高分文档，其余通过 CDF 抽取。

```bash
python scripts/sample/hard_cdf_sample.py \
    --input_path /runs/zh_gc/annotated --output_path /runs/zh_sample_20 \
    --score_source cdf_gc --score_path /runs/zh_gc/1_gc_data/6_normalized_gc \
    --token_path /runs/zh_tokens/token_count \
    --tasks 8 --workers 4 --unit token --sample_rate 0.2 \
    --direction high --hard_ratio 0.4 --seed 42
```

输出位于 `/runs/zh_sample_20/result/`。使用已标注的文档时，`--score_path` 和 `--token_path` 都可以省略。传入独立的分数或计数目录时，须保持分片数、文件排序及文档行序一致。若重新切分了语料，请使用随文档保存的分数与计数。

改用 `hard_sample.py`、`cdf_sample.py` 或 `random_sample.py` 即可切换策略。随机采样可省略分数相关参数。按文档数分配预算时使用 `--unit doc`。每组实验使用独立输出目录，方便比较采样效果。

## GPU 和任务并行数

- 评分时设置 `CUDA_VISIBLE_DEVICES`。`--gpu_count` 默认使用全部可见卡，也可指定列表中的前 N 张。例如部署分配 `2,5`，设置 `--gpu_count 1` 将只使用 2 号卡。
- 依存句法分析的并行进程数取 `--tasks`、`--workers` 和 `GPU 并行数 × --workers_per_gpu` 三者中的最小值。其余评分阶段只使用 CPU。
- `--tasks` 决定分片数，`--workers` 限制同时运行的工作进程数。改变输入、分片方式、分词器或模型后应使用新的输出目录，避免复用旧检查点。

## 兼容原有 CDF-GC 命令

`scripts/data_select/cdf_gc.py` 仍支持 `--score-only`、`--sample-only` 和一次完成评分与采样。评分调用相同的 GC 阶段。该命令保留原有按 Token 分配预算的概率采样算法，默认高分优先份额为 40%，实际保留量会波动。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/data_select/cdf_gc.py --score-only \
    --input_path /data/zh --glob_pattern "*.jsonl" --output_path /runs/zh_gc \
    --tasks 8 --workers 4 --ltp_model_path /models/LTP/small \
    --tokenizer_path /models/tokenizer.json
```

查看分数后，可以复用缓存执行采样。为每组预算使用不同的输出目录，方便比较。

```bash
python scripts/data_select/cdf_gc.py --sample-only \
    --input_path /runs/zh_gc/annotated \
    --score_path /runs/zh_gc/1_gc_data/6_normalized_gc \
    --output_path /runs/zh_sample_20 --sample_rate 0.2 --workers 4
```

采样时程序按评分分片数分配任务，逐行核对 token 数、原始分量和归一化分量。请勿对分片进行重命名、合并、截断或重新排序。使用相同的输出目录再次执行 `--sample-only` 会重新计算采样概率并替换采样结果。若结果目录中存在本次采样范围之外的 JSONL 分片，程序会停止并提示更换输出目录。

### 一次完成评分与采样

```bash
CUDA_VISIBLE_DEVICES=2,5 python scripts/data_select/cdf_gc.py \
    --input_path /data/zh --output_path /runs/zh_gc_combined \
    --tasks 8 --workers 4 --gpu_count 2 --workers_per_gpu 2 \
    --sample_rate 0.2 --ltp_model_path /models/LTP/small \
    --tokenizer_path /models/tokenizer.json
```

### 兼容命令参数

| 参数 | 类型 | 说明 | 默认值 | 必填 |
|:---|:---|:---|:---|:---|
| `--input_path` | 路径 | 输入 JSONL 文件夹 | — | 是 |
| `--glob_pattern` | 通配符 | 匹配输入文件的模式 | 全部文件 | 否 |
| `--output_path` | 路径 | 输出文件夹 | — | 是 |
| `--score-only` | 标志 | 仅评分，保留所有已评分文档 | False | 否 |
| `--sample-only` | 标志 | 仅采样，输入为 `annotated/` 目录，与 `--score-only` 互斥 | False | 否 |
| `--score_path` | 路径 | 仅采样时指定归一化分量目录 | `output_path/1_gc_data/6_normalized_gc` | 否 |
| `--tasks` | 整数 | 评分时的分片数，仅采样时由缓存自动确定 | 32 | 否 |
| `--workers` | 整数 | 各阶段并行工作进程数上限 | 32 | 否 |
| `--gpu_count` | 整数 | 并行 GPU 数量 | 全部可见 GPU | 否 |
| `--workers_per_gpu` | 整数 | 依存分析阶段每 GPU 的 worker 数 | 1 | 否 |
| `--sample_rate` | 浮点数 | 目标 token 比例，范围为 (0, 1] | — | 采样时 |
| `--rate_for_hard_sample` | 浮点数 | 采样量中 hard sample 占比 | 0.4 | 否 |
| `--ltp_model_path` | 路径 | LTP 模型路径 | — | 否 |
| `--tokenizer_path` | 路径 | tokenizer.json 路径 | — | 评分且未复用 Token 数时 |
| `--reuse_tokens` | 标志 | 从输入文档读取 Token 数 | False | 否 |
| `--limit` | 整数 | 每个评分分片最大样本数，单独采样时必须读取整份分片 | -1 | 否 |
| `--rerun` | 标志 | 忽略检查点，全部重跑 | False | 否 |

### 兼容命令输出目录

```
output_path/
├── annotated/                       # 全部已评分文档，保留原文和分数
├── 1_gc_data/
│   ├── 1_dependency_parsing/          # 依存句法分析中间结果
│   ├── 2_part_of_speech_predicting/   # 词性预测中间结果
│   ├── 3_lexical_diversity/           # 词汇多样性指标
│   ├── 4_syntactic_complexity/        # 句法复杂性指标
│   ├── 5_combined_gc/                 # 合并后的 GC 结果
│   └── 6_normalized_gc/              # Min-Max 归一化结果
├── 2_sampling/
│   ├── 1_probability/                # 每条数据的采样概率
│   └── 2_sample_result/              # 最终筛选结果
└── logs/
```

评分结果在 `annotated/` 中，每条文档的 `metadata` 包含 token 数 `token_count`、原始分量 `org_gc`、归一化分量 `normalized_gc` 和用于排序的等权总分 `gc_score`。启用采样后，筛选结果位于 `2_sampling/2_sample_result/`，文档仍保留分数。

## 扩展至其他语言

如需支持新语言，需要扩展以下两个文件。

- `pipeline/cdf_gc/dependency_parser.py` — 新增对应语言的依存分析器
- `pipeline/cdf_gc/part_of_speech_predictor.py` — 新增对应语言的词性标注器

## 目录结构

```
pipeline/cdf_gc/
├── scoring.py                   # 独立评分与兼容命令共用的评分流程
├── gc_calculator.py             # GC 各阶段算子
├── part_of_speech_predictor.py  # 词性标注（中/英）
├── dependency_parser.py         # 依存分析（中文 LTP）
└── cdf_sampler.py               # CDF 概率采样器
```
