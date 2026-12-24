# 文档采样

工作台和 `scripts/sample/` 下的四个脚本使用同一套采样逻辑。四种策略都在全部输入分片上统一分配预算，保留完整文档。评分和 Token 计数都可以复用。

| 策略 | 入口 | 如何选取文档 |
| --- | --- | --- |
| 随机 | `random_sample.py` | 按随机顺序抽取，无需分数 |
| Hard | `hard_sample.py` | 按分数从高到低或从低到高选取，同分时保留分片和行的先后顺序 |
| CDF | `cdf_sample.py` | 按经验累积分布加权抽取，同分文档的权重相同 |
| Hard + CDF | `hard_cdf_sample.py` | 先按 Hard 保留指定份额，再用剩余预算从未入选的文档中做 CDF 采样 |

## 工作台操作

在「配置与运行」中开启「数据采样」，选择已有分数或当前任务将计算的分数。输入没有分数且本次不评分时，可以直接随机采样。需要先看分布时，先关闭采样并完成评分，再到「结果与分析」中选择来源任务和采样方案。独立采样任务保留对应的输入和分数副本。

采样率填写大于 0 且不超过 1 的数，例如 `0.2` 表示 20%。预算根据采样前的全部可用文档计算。

- **文档数**（`doc`）取文档总数与采样率乘积的整数部分。两个分片各有 3 篇和 1 篇文档时，50% 采样会在 4 篇中共选 2 篇。
- **Token 数**（`token`）取 Token 总量与采样率乘积的整数部分。每篇文档需要完整的 Token 计数，可复用元数据中的计数或先开启「Token 计数」。一篇文档超过剩余预算时会跳过它，继续检查下一篇。实际 Token 数可能低于目标，文档保留率也可能与 Token 采样率不同。

例如，总共 10 万个 Token，采样率为 0.2，Hard 份额为 0.5，Hard 阶段最多使用 1 万个 Token。若实际保留 9,800 个 Token，CDF 阶段还可使用 10,200 个 Token。

## 命令行

从仓库根目录运行。下例假设输入有 8 个 JSONL 文件，先前的计数或评分使用同样的 8 个分片。各步骤均可单独执行。

### 随机选取 20% 的文档

```bash
python scripts/sample/random_sample.py \
    --input_path /data/en --output_path /runs/random \
    --unit doc --sample_rate 0.2 --seed 42 --tasks 8 --workers 4
```

### 按 FCD 分数优先保留低分文档

使用 [FCD 评分](fcd.md)生成的分数目录。高分优先可改用 `--direction high`。

```bash
python scripts/sample/hard_sample.py \
    --input_path /data/en --output_path /runs/hard \
    --score_source fcd --score_path /runs/en_fcd/fcd_score \
    --unit doc --sample_rate 0.2 --direction low --tasks 8 --workers 4
```

### 复用 GC 分数按 Token 预算做 CDF 采样

[GC 评分](cdf_gc.md)的 `annotated/` 已包含综合分数和 Token 数，可直接传给采样脚本。采样过程只用 CPU。

```bash
python scripts/sample/cdf_sample.py \
    --input_path /runs/zh_gc/annotated --output_path /runs/cdf \
    --score_source cdf_gc --unit token --sample_rate 0.2 \
    --seed 42 --tasks 8 --workers 4
```

### 分别计算 Token 和 FCD，再做 Hard + CDF 采样

如果已计算 FCD 且保留了原始文件，可在同一批原文上补算 Token。下面用一半预算优先保留高分文档。

```bash
python scripts/calc_score/count_tokens.py \
    --input_path /data/en --output_path /runs/en_tokens \
    --tokenizer_path /models/tokenizer.json --tasks 8 --workers 4

python scripts/sample/hard_cdf_sample.py \
    --input_path /data/en --output_path /runs/hard_cdf \
    --score_source fcd --score_path /runs/en_fcd/fcd_score \
    --token_path /runs/en_tokens/token_count --unit token \
    --sample_rate 0.2 --direction high --hard_ratio 0.5 \
    --seed 42 --tasks 8 --workers 4
```

## 分数与计数的对应关系

输入每行包含非空的 `text`。分数和计数可以直接放在 `metadata` 里，也可通过目录独立传入。原始记录中的同名顶层字段优先于 `metadata`。

| 数据 | 文档内字段 | 外部文件 |
| --- | --- | --- |
| FCD | `fcd_score` | `fcd_score/00000.json` 等，每个分片保存一组数值 |
| GC | `gc_score` 或包含五个分量的 `normalized_gc` | `1_gc_data/6_normalized_gc/00000.jsonl` 等，每篇文档对应一行 |
| Token 数 | `token_count` | `token_count/00000.json` 等，每个分片保存一组非负整数 |

外部文件按分片编号和行序对应原文。请沿用原来的输入内容、文件顺序、匹配规则、`--limit` 和 `--tasks`。可调整 `--workers`。直接提供外部文件时，脚本会核对分片、行数和文档内已有的分数或计数。若记录没有内嵌分数，单凭数组长度无法识别顺序变化。已重排或合并的文档请使用随文档保存的分数和计数。

## 参数与结果

| 参数 | 取值与默认设置 |
| --- | --- |
| `--sample_rate` | 必填，范围 `(0, 1]` |
| `--unit` | `doc`（默认）或 `token`。按 Token 采样时总数须大于零 |
| `--score_source` | `fcd` 或 `cdf_gc`。随机采样默认 `none`，其余策略默认 `fcd` |
| `--score_path` | 独立的分数目录。省略时读取文档内分数 |
| `--token_path` | 独立的计数目录。省略时读取文档内计数 |
| `--direction` | `high`（默认）或 `low`。在混合策略中同时决定 Hard 排序方向和 CDF 的偏好方向 |
| `--hard_ratio` | Hard + CDF 的 Hard 预算份额，范围 `[0, 1]`，默认 `0.5`。0 为纯 CDF，1 为纯 Hard |
| `--seed` | 随机种子，默认 42。Hard 的结果与种子无关 |

CDF 使用文档数或 Token 数计算累计占比。高分优先时，文档的权重为分数不高于它的累计占比。低分优先时，权重为分数不低于它的累计占比。按权重无放回抽取，采样率可以超过 50%。

输出目录应位于输入目录外。每次运行都会重新生成分片索引和选择结果。文档写入 `result/00000.jsonl` 等文件，每个分片保留输入顺序，空分片也会保留。日志和完成标记位于 `logs/counter/` 和 `logs/`。索引位于 `index/`，全局排序在内存中处理分数、计数和行号，无需加载全部正文。

旧命令的 `--token_count_path`、`--token_count_folder` 和 `--lower_is_better` 仍可使用。数字文本文件支持每行一个值，文件名如 `00000.txt`。独立脚本只读取 JSON、JSONL 或数字文本。旧的 `cdf_sample.py` 命令若显式传入 `--hard_sample_ratio`，将使用 Hard + CDF 策略。需要复现实验时，应注意全局预算与旧版[分片采样器](sampler.md)的区别。
