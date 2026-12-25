# 领域大模型训练数据筛选与质量评估平台

## 启动

建议毕业设计使用单进程服务和 SSH 转发。服务器安装下方依赖、NLTK 语料和 FCD 词典后，在仓库根目录启动。将账号密码替换为自己的值。

```bash
WEBUI_HOST=127.0.0.1 WEBUI_PORT=7860 WEBUI_AUTH='demo:替换为自己的密码' bash webui/run.sh
```

在本地电脑运行 `ssh -N -L 17860:127.0.0.1:7860 用户名@服务器地址`，保持连接，浏览器打开 <http://127.0.0.1:17860>。首次录制前预跑一次，以确认服务器能加载 fastText 模型和词典。任务和数据集保存在服务器的 webui/tasks 和 webui/workspace，请保留这两个可写目录。不同账号共享文件和任务，仅供可信人员使用。不要启动多个进程共用工作目录。

对外监听时必须显式设置非默认认证，服务器目录导入默认关闭。可设置 `WEBUI_IMPORT_ROOT=/data/corpus` 限定允许导入的目录，回环监听时也可使用该限制。通过代理提供远程访问时请启用 HTTPS 并支持流式响应。上传 JSONL 和 ZIP 无需配置目录。

在仓库根目录运行（推荐 Python 3.12）：

```bash
python -m pip install -e ".[workbench]"
python -m nltk.downloader -d webui/.cache/nltk_data \
  wordnet stopwords punkt_tab averaged_perceptron_tagger_eng
WEBUI_AUTH="1:1" python webui/app.py
```

访问 <http://localhost:7860>。`WEBUI_AUTH` 使用 `用户名:密码` 格式，多个账号以逗号分隔；未设置时使用 `admin:datatrove2024`。认证由 Gradio 服务端执行。默认仅监听本机；需要远程访问时设置 `WEBUI_HOST`。端口可由 `WEBUI_PORT` 指定。关闭认证仅适用于本机测试。

数据清洗还依赖 datatrove 的语言识别模型、分词器和过滤器依赖；首次运行可能下载模型。FCD 的 [词典资源](../src/datatrove/pipeline/fcd/build_dict/README.md)可直接从版本 Release 下载 `fcd_data.zip` 并解压到 `src/datatrove/pipeline/fcd/build_dict/`；整个 data 目录不纳入 Git，普通用户无需本地构建。NLTK 语料使用上述命令安装。可用 `NLTK_DATA` 指向已有语料目录。

Windows 本地开发与回归测试可在仓库根目录用 PowerShell 执行：

```powershell
conda create -n datatrove python=3.12 pip
conda activate datatrove
python -m pip install -e ".[workbench-test]"
$env:WEBUI_AUTH="1:1"
python webui/app.py
```

此环境包含 WebUI、常用处理依赖和回归测试工具；CUDA / LTP、KenLM 困惑度模型需另行配置。Windows 上安装 Microsoft C++ Build Tools 后，在仓库根目录运行 `./scripts/setup_fasttext_windows.ps1` 构建语言过滤依赖；默认工具链目录为 `C:\BuildTools`，可用 `-ToolchainSetup` 指定其他路径。该脚本设置 C++17、兼容的 pybind11 与 Windows 类型别名；普通 `fasttext-wheel` 不能替代 NumPy 2 兼容包。运行针对性回归测试：`python -m pytest tests/test_webui.py tests/pipeline/test_fcd_resources.py -q`。

实际 FCD / Hard 50% / 统计与导出验收可运行 `python webui/verify_fcd.py`；结果写入隔离缓存目录，不覆盖现有演示任务。

## 操作流程

1. **添加数据集**：上传 JSONL、包含 JSONL 的 ZIP，或指定服务器目录。每行是 JSON 对象，必须有非空字符串 `text`，`id` 和 `metadata` 可选。导入时校验全部记录；ZIP 内同名文件会自动编号，避免覆盖。
2. **预览**：选择左侧数据集，查看文件数或修改名称。预览默认收起，不读取记录；展开加载前 20 行，在表格内下滑接近底部时每次追加 20 行，也可点击“加载下 20 行”。至多预览 5 页、100 行，尚有内容时用省略号提示。表格显示两行摘要，点击单元格才读取完整正文；元数据使用独立 JSON 代码块、4 空格缩进，正文和元数据均可复制。收起或切换数据集、任务后清空预览和详情，再次展开从前 20 行开始。
3. **创建任务**：在数据集详情页点击“使用此数据集新建任务”。平台复制当前数据集作为任务输入，后续修改原数据集不会改变已有任务的输入副本。
4. **配置与运行**　默认清洗中文和英文语料。可独立开关语言过滤、质量筛选、MinHash 去重与隐私信息替换。语言和质量的总开关会暂时禁用组内参数，重开时恢复原选择。[规则和命令行参数](../docs/data_cleaning.md)列出了全部选项。运行期间可以切换到其他任务，同一时刻只能运行一条流水线。
5. **结果与分析**　只统计本次启用的处理阶段。输出预览最多展示 100 行，下载 ZIP 或保存为新数据集可以取得完整结果。全部被过滤时显示 0 条，仍可查看清洗详情。
   - 在「清洗详情」选择阶段并展开「被清洗内容」。下拉菜单列出每个原因和移除条数，可同时勾选多个原因后点「筛选」。点「重置」恢复该阶段的全部移除记录。
   - 每页显示 20 条，可用「上一页」「下一页」翻页，或输入页码后回车或点「跳转」。点击记录查看原文与首个未通过的规则。清洗记录可以翻到最后一页，不受输出预览的 100 行限制。
6. **采样**　在「配置与运行」打开「数据采样」，选择本次计算或输入中已有的分数，也可以只做随机采样。要先看分布，可先关闭采样，完成评分后在「结果与分析」的「从已有任务采样」中指定来源任务，再点击「新建采样任务」。平台会保存采样前的文档和分数副本，需额外磁盘空间。可基于同一任务多次采样。

## GC 部署

启动前按服务器实际分配的设备及模型位置设置环境变量。例如，允许使用物理卡 2 和 7 时可运行以下命令。

```bash
export CUDA_VISIBLE_DEVICES=2,7
export WEBUI_LTP=/models/LTP/small
export WEBUI_TOKENIZER=/models/tokenizer.json
bash webui/run.sh
```

「GPU 并行数」选择前 N 张可见卡，默认 1。部署时还可用 `WEBUI_CUDA` 进一步限定可选设备列表。两项都未设时默认使用 0 号设备。单卡进程数与卡数分别配置，依存句法分析的并发还受分片数和最大工作进程数限制。评分完成后，采样仅使用 CPU。

## 配置与恢复

- 「最大工作进程数」默认是 4，可输入 1–32 的整数，也可用左侧下箭头减 1、右侧上箭头加 1。滚动页面不会修改数值。
- 点击任务标题右侧的「重命名」可修改名称，按 Enter 保存。删除任务有独立确认。
- 运行期间每 3 秒更新两行进度。上方将启用的语言过滤、质量筛选、去重、计数、评分和采样等阶段平分为等宽段，显示当前阶段序号和总进度。下方显示当前执行步骤及已完成的子任务数。GC 依存分析切换到词性标注时，阶段内的进度继续累计。分片准备和整理输出不单独占用进度段。
- “开始处理 / 重新运行”使用当前表单配置，重新计算并清理该任务旧的中间缓存和输出。
- “继续运行”适用于失败或停止的任务，使用上次保存的配置与已完成阶段缓存；表单修改不会改变续跑配置。
- 继续运行成功提交后，当前任务的表单恢复上次运行配置，并清除其会话草稿；其他任务的草稿保留。提交失败时不清除草稿。
- 配置草稿按任务保留在当前会话中；切换任务、刷新状态和重命名不会覆盖草稿。刷新整个网页后恢复上次运行的配置。
- 未启用步骤的参数不可编辑，配置区会提前提示语言和步骤冲突。任务运行时配置锁定，完成或停止后恢复。
- 结果页对待运行、运行中、停止和失败分别显示说明；只有完成任务才显示统计，零输出时隐藏空预览并禁用保存。纯清洗任务不显示分数分布。
- “停止”终止任务的实际子进程，完成退出后状态变为“已停止”。服务重启后遗留的运行状态会标记为停止。
- Windows 上停止操作会终止任务的整个子进程树；结果统计在当前服务进程内缓存，文件新增、删除、大小或修改时间变化后自动重算。首次查看仍需要读取相关文件。
- 删除任务需要二次确认，原始数据集不会被删除。
- 添加数据集弹窗支持 Escape 关闭和键盘焦点循环；弹窗打开时底层页面不可操作，关闭后焦点返回添加按钮。

## 打分与采样范围

- **FCD** 面向英文，可在 CPU 上评分，分数保存在输出记录的 `metadata.fcd_score`。分布图统计采样前的全部已评分记录，按 100 个等宽桶计算概率密度和累计比例。
- **CDF-GC** 面向中文。评分需要 CUDA GPU、Tokenizer 文件和 LTP 模型，独立采样只需 CPU。可以分别查看综合分数和归一化分量的分布。输出记录包含 `metadata.gc_score` 和 `metadata.normalized_gc`。
- 两种评分方式各自运行。开启目标语言筛选时，FCD 只选英文，CDF-GC 只选中文。关闭目标语言筛选时，需要自行确认语种。
- 输入每篇文档的 `metadata.fcd_score`、`metadata.gc_score` 或完整 `metadata.normalized_gc` 可直接用于采样。同一种分数重新计算时使用新值。来源任务切换后，采样会使用该任务对应的文档和分数。
- 开启「Token 计数」后用指定分词器统计长度。每篇文档都已有 `token_count` 时可直接使用；没有完整计数时，选择 GC 会自动开启计数。未计算时结果页将 Token 数标为「未计算」。
- 随机、Hard、CDF 和 Hard + CDF 均支持文档或 Token 预算。直接输入采样率，例如 `0.2`。Hard 支持高分和低分优先，混合策略可设置 Hard 占采样预算的份额。按文档数采样时在全部分片上统一向下取整；按 Token 采样时保留整篇文档，不超过预算。详见[采样脚本、参数与示例](../docs/sampling.md)。
- 结果页分别列出采样前后文档数、Token 数和所选单位的实际采样率。文档保留率始终相对于原始输入计算。

## 毕业设计演示

中文财经与英文 MMedC 的分步演示见[录屏验收清单与分镜](RECORDING.md)。分数图横轴显示实际分数，GC 分量显示归一化值。全部文档同分时，左图直接标注该分数，右图在该点跳至 1。

当前本地仅保留一个原始测试数据集和一个已完成的英文清洗、FCD、Hard 50% 演示任务。配置、实际结果与复核步骤见 [DEMO.md](DEMO.md)；历史联调证据见 [VERIFICATION.md](VERIFICATION.md)。

## 文件位置

| 内容 | 路径 |
|---|---|
| 数据集 | `webui/workspace/<名称>/` |
| 任务输入副本 | `webui/tasks/task_N/input/` |
| 独立采样任务的分数副本 | `webui/tasks/task_N/scores/` |
| 任务配置、状态、日志 | `config.json`、`status.json`、`task.log` |
| 最终 JSONL 输出 | `webui/tasks/task_N/output/` |
| 下载压缩包 | `webui/tasks/task_N/result_task_N.zip` |
| 分阶段结果及被过滤记录 | `webui/tasks/task_N/work/data_clean/` |
| NLTK 本地语料 | `webui/.cache/nltk_data/` |

运行数据、缓存和 `webui/test_data/` 均已排除出 Git。旧版本生成的任务结果不会被自动重写；需要重新运行才能应用最终结果收集修复。
