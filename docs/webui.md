# 工作台部署与使用

工作台通过 Gradio 提供桌面网页，数据集、任务和结果保存在运行服务的机器上。下面的命令从仓库根目录执行。

## 本地启动

```bash
conda create -n datatrove python=3.12 pip
conda activate datatrove
python -m pip install -e ".[workbench]"
python webui/app.py
```

浏览器打开 <http://127.0.0.1:7860>。Windows 和 Linux 均可使用 Python 入口。环境已创建时，从激活环境开始。Windows 下清洗所需的 fastText 安装步骤见[工作台环境说明](../webui/README.md)。

## Linux 服务器启动

在已激活的环境中执行以下命令，自行设置登录密码。账号配置格式为 `用户名:密码`，多个账号用英文逗号分隔。

```bash
read -rsp "WebUI password: " webui_password; echo
export WEBUI_AUTH="admin:${webui_password}"
unset webui_password
export WEBUI_HOST=127.0.0.1
export WEBUI_PORT=7860
bash webui/run.sh
```

保持服务运行，在自己电脑的另一个终端执行下方命令，将 `user@server` 换成 SSH 登录地址，然后打开 <http://127.0.0.1:7860>。如改了服务端口，请同步修改转发目标端口。

```bash
ssh -N -L 7860:127.0.0.1:7860 user@server
```

需要受控内网直连时，启动前将 `WEBUI_HOST` 设为 `0.0.0.0`，配置账号和网络访问权限，再通过服务器的实际 IP 和端口访问。Python 入口和 Bash 脚本使用相同的环境变量。前台运行时按 Ctrl+C 停止服务。

## 运行任务

1. **导入语料**　选择「添加数据集」，把本机 JSONL 或 ZIP 拖入虚线框，或点击框内任意位置选取文件。也可填写服务进程可读的目录。
2. **配置清洗与评分**　选中数据集，在详情页点击「使用此数据集新建任务」。任务使用输入副本。可分别开关语言匹配、语言置信度、Gopher 重复检测、Gopher 文本质量、FineWeb 版式质量、MinHash 去重与隐私信息替换。规则说明见[中英文清洗](data_cleaning.md)。在「文档评分」选择 [FCD](fcd.md) 或 [CDF-GC](cdf_gc.md)，也可只清洗。
3. **运行。** 点击「开始处理」。切换任务后，后台处理继续执行。服务同时运行一条流水线。「继续运行」使用上次配置恢复已完成阶段；重新运行须确认替换旧结果。
4. **核对输出。** 在「结果与分析」查看各阶段记录数。总保留率等于最终输出条数除以输入条数。展开预览可检查正文和元数据，下载 ZIP 可取得完整输出。
5. **按评分采样**　评分默认保留所有文档。查看「分数分布」后，在「从已有任务采样」中指定来源任务、采样依据、单位与比例，点击「新建采样任务」。也可预先启用「数据采样」随本次评分运行。随机采样无需评分。按 Token 预算采样需要已有计数或打开「Token 计数」。
6. **切换与重命名**　从左侧选择任务，点击标题右侧的「重命名」编辑。执行时可查看阶段序号、总进度和当前子任务计数。

部署 GC 时可通过 `CUDA_VISIBLE_DEVICES` 指定设备列表，任务的 GPU 并行数以部署卡数为上限。详见[部署示例](../webui/README.md#gc-部署)和[采样策略](sampling.md)。

## 数据与模型位置

| 位置 | 内容 |
|---|---|
| `webui/workspace/<数据集名>/` | 导入或从任务结果保存的 JSONL |
| `webui/tasks/task_N/input/` | 本次任务的输入副本 |
| `webui/tasks/task_N/scores/` | 独立采样任务的分数副本，与输入分片一一对应 |
| `webui/tasks/task_N/work/` | 清洗、打分、采样的中间结果 |
| `webui/tasks/task_N/output/` | 最终 JSONL，可在页面下载 |
| `webui/tasks/task_N/` | 配置、状态和日志 |

服务账号需要能够写入数据集和任务目录。FCD 要在运行服务的机器上安装词典与 NLTK 语料。CDF-GC 需要该机器上的 CUDA、LTP 模型目录和 tokenizer 文件。演示任务的操作顺序见[演示说明](../webui/DEMO.md)。
