# 命令行工具索引

以下命令从仓库根目录执行。清洗和筛选的完整用法见 [数据清洗](data_cleaning.md)、[FCD](fcd.md) 和 [CDF-GC](cdf_gc.md)。

## 文件合并与拆分

```bash
# 拆分为指定文件数
python scripts/merge_split/split.py \
    --input_path /path/to/data --output_path /path/to/output \
    --output_file_count 10

# 拆分，每文件最多 N 行
python scripts/merge_split/split.py \
    --input_path /path/to/data --output_path /path/to/output \
    --max_rows_per_file 5000

# 合并为指定文件数
python scripts/merge_split/merge.py \
    --input_path /path/to/data --output_path /path/to/output \
    --output_file_count 4
```

## 全部脚本

| 脚本 | 功能 |
|------|------|
| `scripts/calc_score/calc_gc.py` | [独立计算 GC 分数](cdf_gc.md)，可复用 Token 计数 |
| `scripts/calc_score/calc_fcd.py` | 计算 FCD 分数 |
| `scripts/calc_score/calc_ppl.py` | 计算困惑度 |
| `scripts/calc_score/count_tokens.py` | 统计 token 数 |
| `scripts/calc_score/fineweb_edu.py` | 计算 FineWeb-Edu 分数 |
| `scripts/data_select/cdf_gc.py` | CDF-GC 完整流水线 |
| `scripts/data_select/eta_dacp.py` | ETA-DACP 数据筛选 |
| `scripts/sample/cdf_sample.py` | CDF 采样 |
| `scripts/sample/hard_sample.py` | Hard 高分或低分优先采样 |
| `scripts/sample/hard_cdf_sample.py` | [Hard + CDF 混合采样](sampling.md) |
| `scripts/sample/random_sample.py` | 随机采样 |
| `scripts/merge_split/split.py` | 文件拆分 |
| `scripts/merge_split/merge.py` | 文件合并 |
| `scripts/sort/sort_data_by_score.py` | 按分数排序 |
| `scripts/data_clean/language_filter.py` | 语言过滤 |
| `scripts/data_clean/quality_filter.py` | 文本质量筛选 |
| `scripts/data_clean/minhash.py` | MinHash 去重及可选隐私处理 |
| `scripts/data_clean/data_cleaning.py` | 串联上述清洗阶段 |

## 通用参数

大多数脚本共享以下参数（`merge.py` 使用独立参数，见 `--help`）：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input_path` | 输入 JSONL 文件夹 | — |
| `--glob_pattern` | 文件匹配模式 | 全部 |
| `--output_path` | 输出文件夹 | — |
| `--tasks` | 任务数（数据分片数） | 32 |
| `--workers` | 并行 worker 数 | 32 |
| `--limit` | 每 worker 最大处理数（测试用） | -1 |
| `--rerun` | 忽略检查点重跑 | False |
