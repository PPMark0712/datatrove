# FCD (Frequency-Concept Difficulty)

英文文本词汇难度评分方法。对每篇文档中的词汇从**词频难度**和**概念难度**两个维度评分，综合得到文档级难度分数。

## 原理

### 词频难度

基于 Google Ngram 词频，通过 sigmoid 函数映射到 [0,1]：

```
freq_difficulty = 1 - sigmoid(freq_scaling_factor * (log_freq - log_freq_center))
```

其中 `log_freq_center` 默认取基础词表（Oxford 5000 A1/A2）词频的第 10 分位数。

### 概念难度（仅名词）

基于 WordNet 上义词层次结构，计算每个名词 synset 到基础词集合的最短距离，再通过对数归一化：

```
concept_difficulty = log(distance + 1) / log(max_distance + 1)
```

### 词级综合

- **名词**：`score = freq_difficulty^w_f * concept_difficulty^(1-w_f)`（默认 `w_f=0.5`）
- **非名词**：`score = freq_difficulty`

### 文档级聚合

- 短文档（≤20 词）：直接 power mean（α=1.5）
- 长文档：按 top 90% 分位和其余部分加权合并（top_weight=0.7）
- 最终分数：`noun_weight * noun_difficulty + (1 - noun_weight) * non_noun_difficulty`（默认 `noun_weight=0.7`）

## 数据文件

FCD 计算依赖三个数据文件，位于 `pipeline/fcd/build_dict/data/`。整个 data 目录均不纳入 Git；从 GitHub Release 下载 `fcd_data.zip`，解压到 `src/datatrove/pipeline/fcd/build_dict/` 即可使用，无需本地构建词典。

| 文件 | 说明 |
|------|------|
| `basic_words.txt` | Oxford 5000 中 CEFR A1/A2 级别的基础词汇表 |
| `dis_to_basic.txt` | WordNet synset 到基础词的最短距离 |
| `word_freq.txt` | 基于 Google Ngram 的词频表 |

从[项目首页](../README.md)下载并校验 Release 词典 ZIP。第四个文件 `oxford_5000.csv` 是复现基础词表的输入。构建方法见[词典资源说明](../src/datatrove/pipeline/fcd/build_dict/README.md)。

## 核心算子

`FcdCalculator` — 读取文档文本，输出每篇文档的 FCD 难度分数。

### 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `output_folder` | — | 输出目录 |
| `freq_scaling_factor` | 0.7 | sigmoid 缩放因子 |
| `w_f` | 0.5 | 词频与概念难度的几何加权指数 |
| `power_mean_alpha` | 1.5 | power mean 的 α 参数 |
| `agg_top_quantile` | 0.9 | 长文档聚合的 top 分位阈值 |
| `agg_top_weight` | 0.7 | top 分位的权重 |
| `noun_weight` | 0.7 | 名词难度在最终分数中的权重 |

## 从打分到筛选

工作台中选择英文数据集，在「文档评分」选择 FCD。开启目标语言筛选时只选英文。默认输出所有已评分文档，每条记录的 `metadata.fcd_score` 保存难度分。可在结果页先查看全部分数的分布，再选择 Hard、CDF、Hard + CDF 或随机采样，设置目标比例并点击「新建采样任务」。如果已确定策略，也可在开始处理前开启「数据采样」。

以下 Bash 示例从仓库根目录执行，先为样例打分，再按文档数保留一半。首次运行先下载首页列出的词典，并安装 NLTK 语料：

```bash
python -m nltk.downloader -d webui/.cache/nltk_data wordnet stopwords punkt_tab averaged_perceptron_tagger_eng
python scripts/calc_score/calc_fcd.py \
    --input_path webui/test_data --glob_pattern "test.jsonl" \
    --output_path runs/fcd --nltk_path webui/.cache/nltk_data --tasks 1 --workers 1
python scripts/sample/hard_sample.py \
    --input_path webui/test_data --glob_pattern "test.jsonl" \
    --score_path runs/fcd/fcd_score --output_path runs/hard \
    --sample_rate 0.5 --unit doc --tasks 1 --workers 1
```

命令行打分输出为 `runs/fcd/fcd_score/` 中按分片排列的 JSON 分数数组，采样结果位于 `runs/hard/result/`。两步必须使用相同的输入文件、记录顺序、文件匹配规则和任务分片数，以保持分数与文档对应。Hard 默认在所有分片上按分数从高到低选取，目标文档数统一向下取整。可用 `--direction low` 改为低分优先。Token 预算和混合采样见[采样脚本](sampling.md)。

## 目录结构

```
pipeline/fcd/
├── fcd_calculator.py       # 核心计算器
└── build_dict/
    ├── data/               # Release ZIP 解压目录；全部 gitignore
    ├── package_data.py     # 打包或校验 Release ZIP
    ├── prepare_local.py    # 从本地 CSV 和词频表复现资源
    ├── get_basic_words.py  # 提取 Oxford 5000 基础词
    ├── calc_word_freq.py   # 计算词频表
    ├── calc_dis_to_basic.py # 计算 WordNet 距离
    └── download_google_ngram.py # 下载 Google Ngram 数据
```
