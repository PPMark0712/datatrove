# 数据清洗 (Data Cleaning)

在「配置与运行」里，语言过滤、质量筛选、MinHash 去重和隐私脱敏可以分别启停。语言和质量各有一个总开关，关闭后跳过全部子规则。只关掉部分子规则时，其余规则仍按原顺序执行。新任务默认启用所有规则，旧任务缺少开关配置时沿用这一默认值。

## 规则与命令行开关

| 规则 | 作用 | 命令行关闭参数 |
|---|---|---|
| 语言过滤 | 使用 fastText 识别语言并执行所选检查 | `--no-language-filter` |
| 目标语言 | 只保留预测语言在目标列表中的文档 | `--no-language-match` |
| 语言置信度 | 保留最高预测概率至少为 0.65 的文档 | `--no-language-score` |
| 质量筛选 | 依次执行开启的 Gopher 和 FineWeb 规则 | `--no-quality-filter` |
| Gopher 重复检测 | 识别同一篇文档中重复的段落、行与词组 | `--no-gopher-repetition` |
| Gopher 文本质量 | 检查词数、平均词长、停用词和异常符号 | `--no-gopher-quality` |
| FineWeb 版式质量 | 检查行末标点、短行、重复行和换行比例 | `--no-fineweb-quality` |
| MinHash 去重 | 在多篇文档间识别近似副本，每组保留一篇 | `--no-minhash` |
| 隐私脱敏 | 替换正文里的邮箱和公网 IPv4 地址 | `--no-pii` |

处理短文本时，可以先关闭 Gopher 文本质量和 FineWeb 版式质量，避免词数下限和短行规则剔除有效样本。若只想脱敏，关闭语言、质量和 MinHash 三项即可。

## 单独执行清洗阶段

工作台按配置依次调用以下入口。每个脚本都可以直接读取普通 JSONL 目录。质量筛选和 MinHash 的输入布局默认为 `raw`。串联时要指定上一步的目录布局，只让通过的文档进入下一个阶段。

```bash
python scripts/data_clean/language_filter.py \
  --input_path /data/raw --output_path /runs/clean --languages en --tasks 8 --workers 4
python scripts/data_clean/quality_filter.py \
  --input_path /runs/clean/1_language_filter/output --input_layout language \
  --output_path /runs/clean --tasks 8 --workers 4
python scripts/data_clean/minhash.py \
  --input_path /runs/clean/2_quality_filter --input_layout quality \
  --output_path /runs/clean --pii --tasks 8 --workers 4
```

跳过质量筛选时，MinHash 可使用 `--input_layout language` 直接读取语言过滤的输出。独立的 MinHash 脚本用 `--pii` 开启隐私处理，配合 `--no-minhash` 可单独脱敏。组合入口 `data_cleaning.py` 保留原有默认值。更换输入或规则时请使用新的输出目录，以免复用旧的完成标记。

## 查看清洗结果

WebUI 的「结果与分析」提供「清洗详情」，按语言过滤、质量过滤、MinHash 去重查看被移除的记录。展开「被清洗内容」后，可在清洗原因下拉菜单查看各原因的移除条数，勾选一个或多个原因后点「筛选」，查看符合任一所选原因的记录及总数。未勾选或点「重置」时展示该阶段全部移除记录。切换阶段或重新筛选回到第 1 页，翻页时清空上条详情。点击记录可查看完整原文和 metadata 中的 `filter_reason`。即使最终输出为空也可查看清洗详情。采样未选中的记录不包含在内。

首次查看某阶段时，平台逐行扫描该阶段的排除文件，在任务的 `work/.cache/audit-<stage>.sqlite3` 中缓存文件签名、原因计数和记录的字节位置，不复制正文。后续翻页按索引定位，每次只读当前页的至多 20 条记录，可以直接跳到任意页。排除文件新增、删除或变更后，下次访问该阶段时会更新索引。原有任务无需重新清洗。

新任务将语言过滤原因（`other_language` / `low_language_score`）及去重原因（`minhash_duplicate`）保存到排除文件的 metadata。旧记录缺少原因时，预览根据排除目录补充，并通过 `filter_reason_source` 标注推断来源，不改写原文件；旧语言排除目录无法区分非目标语言和低置信度，界面会明确说明。预览中的 `filter_reason_description` 为中文解释，`cleaning_stage` 为清洗阶段。串行过滤只记录首个未通过的规则。

各阶段的排除文件保存在相应的 `removed/` 子目录。隐私脱敏只作用于最终输出的正文，原始数据、排除记录和元数据可能仍含敏感信息。

## 选择保留语言

| 输入与目的 | 命令行参数 | 下一步 |
|---|---|---|
| 中文语料 | `--languages zh` | 将 `3_minhash_deduplication/zh/4_result/output/` 作为 [CDF-GC](cdf_gc.md) 的输入 |
| 英文语料 | `--languages en` | 将 `3_minhash_deduplication/en/4_result/output/` 作为 [FCD](fcd.md) 的输入 |
| 混合语料 | `--languages zh en` | 保留两种语言，分别执行质量过滤和去重 |

输入为含 `text` 字段的 JSONL。WebUI 默认保留中文和英文，独立命令行脚本默认仅保留中文。启用任一语言检查时需要 fastText 模型，离线部署应提前准备。Windows 的 fastText 安装方法见[环境说明](../webui/README.md)。关闭目标语言限制后，使用 FCD 或 CDF-GC 评分前请自行确认输入语种。

## 整体流程

```
原始数据
  │
  ▼
[阶段 1] 语言过滤
  ├── LanguageFilter（fastText 语言检测）
  └── 置信度阈值过滤（≥ 0.65）
  │
  ▼
[阶段 2] 质量过滤（按语言独立执行）
  ├── GopherRepetitionFilter（文档内重复检测）
  ├── GopherQualityFilter（词数/符号比/格式规则）
  └── FineWebQualityFilter（行末标点/短行/去重字符比）
  │
  ▼
[阶段 3] MinHash 去重（按语言独立执行）
  ├── Stage 1: 计算 MinHash 签名
  ├── Stage 2: 桶内匹配重复文档对
  ├── Stage 3: Union-Find 聚类
  └── Stage 4: 过滤重复文档
  │
  ▼
最终输出（可独立启用 PII 脱敏）
```

## 阶段 1：语言过滤

使用 fastText（`ft176` 后端）最高分的语言作为预测结果。只开启目标语言时，低置信度的目标语种也可通过。只开启置信度检查时，所有达到阈值的语种都可通过。

| 参数 | 说明 |
|------|------|
| 目标语言 | 默认 `zh`，可指定多个（如 `--languages zh en`） |
| 置信度阈值 | 0.65，低于此值的文档被移除 |

关闭语言总开关或同时关闭两个子规则时，脚本跳过 fastText，保留输入的语言标注。此时若启用了质量筛选或 MinHash，脚本先按已有的 `zh` 或 `en` 标注选择分词器。其余文档含汉字时按中文分词，其他文本进入 `und` 分组。分组只用于后续处理，不会写回语言标注。非中英文分组使用通用分词器，跳过 Gopher 的英文停用词要求。

## 阶段 2：质量过滤

已开启的过滤器串行执行，文档未通过其中任一规则时即被移除。

### GopherRepetitionFilter

检测文档内部的重复内容（基于 Gopher 论文 arXiv:2112.11446）：

| 指标 | 默认阈值 | 说明 |
|------|----------|------|
| 重复行比例 | 0.3 | 完全相同的行占比 |
| 重复段落比例 | 0.3 | 完全相同的段落占比 |
| 重复行字符比例 | 0.2 | 重复行的字符占总字符比 |
| 重复段落字符比例 | 0.2 | 重复段落的字符占总字符比 |
| Top n-gram 字符占比 | 2-gram: 0.2, 3-gram: 0.18, 4-gram: 0.16 | 最高频 n-gram 的字符占比 |
| 重复 n-gram 字符占比 | 5-gram: 0.25 ~ 10-gram: 0.17 | 出现多次的 n-gram 字符占比 |

### GopherQualityFilter

基础文档质量规则：

| 指标 | 默认阈值 | 说明 |
|------|----------|------|
| 文档词数 | 50 ~ 100,000 | 过短或过长的文档被移除 |
| 符号词比例 | ≤ 0.1 | `#` 和 `...` 占词数的比例 |
| 项目符号行比例 | ≤ 0.9 | 以列表符号开头的行占比 |
| 省略号结尾行比例 | ≤ 0.3 | 以 `...` 结尾的行占比 |

中英文均启用停用词、平均词长和字母词比例检查。英文沿用 Gopher 默认值（平均词长 3～10、至少 2 个不同的英文停用词）；中文使用 jieba 分词，平均词长范围为 1～10，至少包含 2 个不同的中文停用词（的、了、在、是、和、有、也、与、对）。字母词比例下限均为 0.8，中文汉字由 `isalpha()` 识别。这些中文参数是初始启发式配置，正式实验前仍应抽样评估误删率。

### FineWebQualityFilter

基于 FineWeb 的额外质量规则：

| 指标 | 默认阈值 | 说明 |
|------|----------|------|
| 行末标点比例 | ≥ 0.12 | 以终止标点结尾的行占比 |
| 短行比例 | ≤ 0.67 | 长度 ≤30 字符的行占比 |
| 字符去重比例 | ≤ 0.01 | 重复行字符占总字符比 |
| 换行/词比 | ≤ 0.3 | 换行符数/词数，检测列表类页面 |

## 阶段 3：MinHash 去重

使用 MinHash LSH（Locality-Sensitive Hashing）进行模糊去重，相似度约 0.72 以上的文档会被识别为重复。

### 配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 哈希函数 | SHA1, 64-bit | 精度与碰撞率的平衡 |
| 桶数 | 14 | LSH 桶数量 |
| 每桶哈希数 | 8 | 每个桶内的哈希数量 |
| n-gram | 5 | 文本分词粒度 |
| 隐式相似度阈值 | ~0.72 | `(1/14)^(1/8)` |

### 四个子步骤

1. **签名计算**：文本预处理（小写化、去标点、空白规范化）→ 生成 5-gram shingles → SHA1 哈希 → MinHash 签名
2. **桶匹配**：在每个桶内查找签名完全相同的文档对，14 个桶独立并行处理
3. **聚类**：Union-Find 算法将重复对聚合为簇，每簇仅保留一篇文档
4. 根据聚类结果移除重复文档。

Token 计数（提供 `--tokenizer_path` 时启用）和隐私脱敏都可在关闭 MinHash 时独立运行。

## 使用

```bash
python scripts/data_clean/data_cleaning.py \
    --input_path /path/to/data \
    --output_path /path/to/output \
    --languages zh en \
    --tasks 64 --workers 32
```

只执行脱敏时，可以运行以下命令。

```bash
python scripts/data_clean/data_cleaning.py \
    --input_path /path/to/data \
    --output_path /path/to/masked \
    --no-language-filter --no-quality-filter --no-minhash \
    --tasks 1 --workers 1
```

命令行修改规则后请使用新的输出目录，避免复用上次运行的中间结果。相同配置可以沿用原目录继续执行。

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input_path` | 输入数据目录 | — |
| `--output_path` | 输出目录 | — |
| `--languages` | 目标语言列表 | `zh` |
| `--tasks` | 任务数 | 32 |
| `--workers` | 并行 worker 数 | 32 |

## 输出目录结构

最终结果始终写入 `3_minhash_deduplication/*/4_result/output/`，即使关闭 MinHash 也沿用该路径。只做脱敏或全部关闭时，分组名为 `all`。以下目录仅在对应步骤运行并产生数据时出现。

```
output_path/
├── 1_language_filter/
│   ├── output/{language}/         # 预测语言
│   └── removed/                   # 语言或置信度未达标
├── tokenizer_groups/              # 跳过语言过滤并且下游需要分词时使用
│   └── output/{language}/
├── 2_quality_filter/
│   └── {language}/
│       ├── output/                # 通过质量过滤的文档
│       └── removed/               # 被过滤的文档（附 filter_reason）
├── 3_minhash_deduplication/
│   └── {language}/
│       ├── 1_signatures/          # MinHash 签名
│       ├── 2_buckets/             # 桶匹配结果
│       ├── 3_remove_ids/          # 待移除的重复记录 ID
│       └── 4_result/
│           ├── output/            # 最终清洗结果
│           └── removed/           # 重复文档
└── logs/
```
