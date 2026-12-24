# DataTrove 数据筛选与质量评估平台

本项目基于 Hugging Face DataTrove，为训练语料提供中英文清洗、英文词汇难度筛选（FCD）和中文生成复杂度筛选（CDF-GC）。同一套处理步骤可以从 Web 工作台运行，也可以通过命令行批量执行。DataTrove 的执行器、数据读写和基础算子见仓库内的[上游原始 README](README_upstream.md)。

## 启动工作台

从仓库根目录创建 Python 3.12 环境并启动服务：

```bash
conda create -n datatrove python=3.12 pip
conda activate datatrove
python -m pip install -e ".[workbench]"
python webui/app.py
```

打开 <http://127.0.0.1:7860>。直接启动时，默认本地账号为 `admin`，密码为 `datatrove2024`。服务器部署可通过 `WEBUI_AUTH` 设置自己的账号密码，`WEBUI_HOST` 和 `WEBUI_PORT` 设置监听地址和端口。Linux 启动脚本、SSH 访问方式见[部署指南](docs/webui.md)。Windows 数据清洗依赖的 fastText 安装步骤见[环境说明](webui/README.md)。

1. 点击「添加数据集」，选择 UTF-8 JSONL 文件、包含 JSONL 的 ZIP，或填写服务进程能读取的目录。每行是一个 JSON 对象，至少包含非空的 `text` 字符串。可以用[示例数据](webui/test_data/test.jsonl)试运行。
2. 选中数据集，点击「使用此数据集新建任务」。在「配置与运行」按需开关语言过滤、质量筛选、MinHash 去重和隐私信息替换。可在「文档评分」选择 FCD 或 CDF-GC，准备好对应资源后点击「开始处理」。
3. 在「结果与分析」查看各阶段记录数、保留率和分数分布。默认保留所有已评分文档。点击「新建采样任务」可基于完整评分尝试不同策略，无需再次清洗或评分。已确定采样方案时，也可在配置页开启「数据采样」。
4. 展开预览检查正文和元数据，下载 ZIP 或保存为新数据集。标题下方显示阶段总进度和当前子任务进度，详情见「运行日志」。

## 选择处理流程

| 要完成的任务 | 工作台配置与输出 | 使用文档 |
|---|---|---|
| 清洗中文或英文语料 | 选择保留语言，经语言过滤、质量过滤、MinHash 去重和隐私格式化，得到清洗后的 JSONL | [中英文清洗与两种语言的规则](docs/data_cleaning.md) |
| 按英文词汇难度筛选 | 启用 FCD，在 CPU 上打分。可保留全部分数，或按 文档数或 Token 数执行随机、Hard、CDF、Hard + CDF 采样 | [FCD 打分与筛选](docs/fcd.md) · [采样策略](docs/sampling.md) |
| 按中文生成复杂度筛选 | 启用 CDF-GC，配置 CUDA、LTP 模型和 tokenizer，按 GC 分数和文档或 Token 预算筛选 | [CDF-GC 资源、运行与输出](docs/cdf_gc.md) |

清洗可以单独运行。开启目标语言筛选时，FCD 只选英文，CDF-GC 只选中文。关闭语言筛选后，请确认输入语种与评分方式匹配。各专题都提供独立命令行入口。

## 下载 FCD 词典（最新版 Release）

在仓库根目录执行以下整段命令，即可下载、校验并解压到 `src/datatrove/pipeline/fcd/build_dict/data/`。需要已安装 Python；Linux 另需 curl。ZIP 约 91 MB，整个 data 与 dist 目录均不进入 Git。

Linux / macOS：

```bash
mkdir -p dist && \
curl --fail --location --retry 3 --output dist/fcd_data.zip \
  https://github.com/PPMark0712/datatrove/releases/latest/download/fcd_data.zip && \
python3 src/datatrove/pipeline/fcd/build_dict/package_data.py --validate dist/fcd_data.zip && \
python3 -m zipfile -e dist/fcd_data.zip src/datatrove/pipeline/fcd/build_dict
```

Windows PowerShell（先激活 datatrove 环境）：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    New-Item -ItemType Directory -Force -Path dist | Out-Null
    Invoke-WebRequest -Uri 'https://github.com/PPMark0712/datatrove/releases/latest/download/fcd_data.zip' -OutFile dist/fcd_data.zip
    python src/datatrove/pipeline/fcd/build_dict/package_data.py --validate dist/fcd_data.zip
    if ($LASTEXITCODE -ne 0) { throw 'FCD ZIP 校验失败，未解压' }
    Expand-Archive -LiteralPath dist/fcd_data.zip -DestinationPath src/datatrove/pipeline/fcd/build_dict -Force
}
```

NLTK 语料和词典是两套资源。安装步骤及打分命令见 [FCD 使用指南](docs/fcd.md)，词典复现与发布见 [资源说明](src/datatrove/pipeline/fcd/build_dict/README.md)。

## 仓库导航

| 位置 | 内容 |
|---|---|
| [docs/](docs/) | 部署、算法和使用指南，以及[命令行工具索引](docs/cli.md) |
| [webui/](webui/) | 工作台、示例数据和[演示流程](webui/DEMO.md) |
| [scripts/](scripts/) | 清洗、打分、采样、拆分与合并的命令行入口 |
| [src/datatrove/pipeline/](src/datatrove/pipeline/) | DataTrove 流水线算子和本项目的筛选实现 |
| [tests/](tests/) | 工作台与处理流程的回归测试 |
