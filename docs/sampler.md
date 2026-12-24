# 分片采样器的 Python 接口

工作台和 `scripts/sample/` 的四种命令行策略见[文档采样](sampling.md)。新脚本使用 `pipeline/samplers/selection.py` 在所有分片上统一计算预算。以下 Python 类保留原有分片行为，用于已有自定义流水线和历史实验。

## 直接使用分片采样器

`datatrove.pipeline.samplers` 导出以下流水线组件。

| 组件 | 行为 |
| --- | --- |
| `HardSampler` | 按分片分数排序，默认高分优先，传入 `higher_is_better=False` 可改为低分优先 |
| `CdfSampler` | 在每个分片上使用 `IndexCdfBalancedSampler`，默认 Hard 份额为 0.4，CDF 部分使用独立概率抽取 |
| `DocumentCounter` | 统计每个分片的文档数，供 `RandomSampler` 读取 |
| `RandomSampler` | 在每个分片内随机抽取文档，默认随机种子为 42 |

`BaseSampler` 读取分片索引，在原始文档流上保留命中记录。需要自定义选择规则时，可以单独使用 `IndexHardSampler`、`IndexCdfSampler`、`IndexCdfBalancedSampler` 和 `IndexRandomSampler`。

按 Token 采样时传入 `unit="token"` 和 `token_count_folder`。Token 数组按文档在原始分片内的行号索引。旧版 Hard 和随机采样会选到累计 Token 数达到或超过目标为止。需要严格控制总预算时，可直接使用[独立采样脚本](sampling.md)。

## 与 GC 组合命令的关系

旧版 [CDF-GC 组合命令](cdf_gc.md)使用 `pipeline/cdf_gc/cdf_sampler.py`。它在全部分片上按 Token 数估计采样概率，先保留最高分的一部分文档，再对其余文档分别做概率抽取。独立脚本 `hard_cdf_sample.py` 支持指定高低分方向、文档或 Token 单位，以及 Hard 预算份额。
