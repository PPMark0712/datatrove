# CDF-GC (Generative Complexity)

文本生成复杂度评分方法，通过语法复杂度指标衡量文本质量，结合 CDF 采样实现数据筛选。目前支持中文（依存分析基于 LTP），词性标注同时支持中英文。

## 在工作台运行

1. 选择中文 JSONL 数据集，新建任务，评分方式选「CDF-GC」。若开启目标语言筛选，只保留中文。填写**服务器可读取**的 `tokenizer.json` 和 LTP 模型目录，选择 CUDA 设备。
2. 默认先评分，保留所有已评分的文档。完成后在「结果与分析」中预览正文和分数，查看各个 GC 分量的分布。
3. 确定 token 预算后，从评分结果创建采样任务。采样任务保存独立的文档与分数副本，可以调整比例后重新运行。这个阶段只用 CPU，原评分结果会保留。

已有明确预算时，也可以在评分前开启「评分后立即采样」。任务直接输出抽取的文档，仍保留采样前的完整评分，方便尝试其他比例。

评分环境需要可用的 CUDA 版 PyTorch 和 LTP。可用 `python -c "import torch; print(torch.cuda.is_available())"` 检查当前 Python 环境是否能访问 GPU。

## 原理

### GC 指标

GC (Generative Complexity) 由 5 个分量组成，分别从词汇多样性和句法复杂度两个维度衡量文本：

| 分量 | 维度 | 计算方式 |
|------|------|----------|
| `pos_ent` | 词汇侧 | 词性标签的信息熵 |
| `con_ent` | 词汇侧 | 实词（名词/动词/形容词/副词）的分布熵 |
| `dep_ent` | 句法侧 | 依存关系标签的信息熵 |
| `avg_dep_height` | 句法侧 | 依存树平均高度 |
| `avg_dep_dis` | 句法侧 | 平均依存距离（词与其 head 的位置差绝对值） |

5 个分量经全局 min-max 归一化后，等权平均得到最终 GC 分数。

### CDF 采样

按 GC 分数排序后，采用混合采样策略：

1. **Hard 段**（高分尾部，默认分配目标 token 预算的 40%）：直接保留 GC 最高的文档（prob=1）
2. **CDF 段**（其余部分，默认分配余下的 token 预算）：采样概率正比于 CDF——GC 越高的文档被选中概率越大

预算按 tokenizer 统计的 token 数分配。概率采样的实际保留量会波动，结果页按文档数计算的总保留率可以与目标采样率不同。

## 流水线步骤

完整流水线包含以下阶段，由 `scripts/data_select/cdf_gc.py` 串联执行：

1. **依存句法分析**（GPU）：`DocumentDependencyParser` — 中文 LTP 模型，输出 words / dep_labels / parents
2. **词性标注**（CPU）：`DocumentPartOfSpeechPredictor` — 中文 jieba / 英文 nltk，同时通过 `TokensCounter` 统计 token 数
3. **指标计算**（CPU）：
   - `LexicalDiversityCalculator` → pos_ent, con_ent
   - `SyntacticComplexityCalculator` → dep_ent, avg_dep_height, avg_dep_dis
   - `GcCombiner` → 合并两侧指标
4. **归一化与分数标注**（CPU）：`GcNormalizer` 全局归一化，`GcAnnotator` 将分量及 token 数写回文档元数据。仅评分在此结束。
5. **可选采样**（CPU）：`ProbabilityCalculator` 计算每篇文档的采样概率，`ProbabilitySampler` 按概率抽取文档。

## 前置准备

- **LTP 模型**：从 Hugging Face 下载 [LTP/small](https://huggingface.co/LTP/small)
- **Tokenizer**：准备目标 LLM 的 `tokenizer.json`（用于 token 计数）

## 使用

### 分步评分与采样

评分时省略采样率，保留 `annotated/` 和 `1_gc_data/6_normalized_gc/` 两个目录的原始分片和行序。减少 `--tasks` 后请使用新的输出目录，`--rerun` 会忽略检查点，但会拒绝混入多余的旧评分分片。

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
export CUDA_VISIBLE_DEVICES=0,1,2,3
python scripts/data_select/cdf_gc.py \
    --input_path /path/to/jsonl_folder \
    --glob_pattern "*.jsonl" \
    --output_path /path/to/output_folder \
    --tasks 64 --workers 32 \
    --workers_per_gpu 4 \
    --sample_rate 0.2 \
    --ltp_model_path /path/to/LTP/small \
    --tokenizer_path /path/to/tokenizer.json
```

## 参数说明

| 参数 | 类型 | 说明 | 默认值 | 必填 |
|:---|:---|:---|:---|:---|
| `--input_path` | 路径 | 输入 JSONL 文件夹 | — | 是 |
| `--glob_pattern` | 通配符 | 匹配输入文件的模式 | 全部文件 | 否 |
| `--output_path` | 路径 | 输出文件夹 | — | 是 |
| `--score-only` | 标志 | 仅评分，保留所有已评分文档 | False | 否 |
| `--sample-only` | 标志 | 仅采样，输入为 `annotated/` 目录，与 `--score-only` 互斥 | False | 否 |
| `--score_path` | 路径 | 仅采样时指定归一化分量目录 | `output_path/1_gc_data/6_normalized_gc` | 否 |
| `--tasks` | 整数 | 评分时的分片数，仅采样时由缓存自动确定 | 32 | 否 |
| `--workers` | 整数 | CPU worker 数 | 32 | 否 |
| `--workers_per_gpu` | 整数 | 依存分析阶段每 GPU 的 worker 数 | 1 | 否 |
| `--sample_rate` | 浮点数 | 目标 token 比例，范围为 (0, 1] | — | 采样时 |
| `--rate_for_hard_sample` | 浮点数 | 采样量中 hard sample 占比 | 0.4 | 否 |
| `--ltp_model_path` | 路径 | LTP 模型路径 | — | 否 |
| `--tokenizer_path` | 路径 | tokenizer.json 路径 | — | 评分时 |
| `--limit` | 整数 | 每个评分分片最大样本数，单独采样时必须读取整份分片 | -1 | 否 |
| `--rerun` | 标志 | 忽略检查点，全部重跑 | False | 否 |

## 输出目录结构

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

## GPU 使用说明

- 仅依存句法分析阶段需要 GPU，其余步骤只用 CPU。依存分析被安排为第一步，完成后即释放 GPU。
- 评分时必须设置 `CUDA_VISIBLE_DEVICES`。`--sample-only` 无需 CUDA、LTP 模型或 tokenizer。
- `--workers_per_gpu` 允许多进程共享同一 GPU（经测试 4 进程共享一张 3090 可达较高利用率）。

## 扩展至其他语言

如需支持新语言，需要扩展以下两个文件：

- `pipeline/cdf_gc/dependency_parser.py` — 新增对应语言的依存分析器
- `pipeline/cdf_gc/part_of_speech_predictor.py` — 新增对应语言的词性标注器

## 目录结构

```
pipeline/cdf_gc/
├── gc_calculator.py             # GC 各阶段算子
├── part_of_speech_predictor.py  # 词性标注（中/英）
├── dependency_parser.py         # 依存分析（中文 LTP）
└── cdf_sampler.py               # CDF 概率采样器
```
