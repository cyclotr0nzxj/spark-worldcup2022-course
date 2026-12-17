# 数据集来源与复算

本实验使用 OpenSportsLab 发布的 [SoccerNet-GAR](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR) 数据集中的全帧率追踪数据（`tracking-full`）。原始数据来自 Gradient Sports（原 PFF FC），由 KAUST 和列日大学团队整理，方法见 [Karki 等的论文](https://arxiv.org/abs/2511.12606)。

追踪片段覆盖 2022 年卡塔尔世界杯全部 **64 场比赛、32 支球队、87,939 个原始事件片段**。追踪采样率约为 **30 帧/秒**，单个片段最多包含 **144 个帧位**（约 4.8 秒），记录双方 22 名球员的平面位置、身份与可见性以及足球的三维坐标（含高度）。与整场连续追踪数据不同，该数据以比赛事件为中心截取短时间轨迹，相邻片段可能重叠，也可能存在无法连续观测的间隔。经筛选与去重后，上下半场（含补时）共 **86,634 个片段**（另有 1,305 个加时片段不纳入统计），去重后得到 **7,049,779 个源帧**（其中 6,382,867 帧可观测到球）。训练、验证和测试三个原始划分分别包含 62,159、12,091、13,689 个事件；接球人预测实验则按比赛划分，详见[传球预测说明](v2-pass-choice.md)。

## 代码和数据分别获取

- **代码**　可浏览或克隆[公开代码仓库](https://github.com/cyclotr0nzxj/spark-worldcup2022-course)。下载源码无需取得原始轨迹。
- **数据**　请使用本人账号登录 Hugging Face，在[数据集主页](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR)阅读页面所列的保密协议（NDA），填写真实信息并提交申请。由 SoccerNet 团队审核，请关注账号绑定邮箱中的个人协议及通知，在页面显示已获得访问权限后下载。具体使用与共享范围以本人接受的条款为准。[SoccerNet 获取说明](https://www.soccer-net.org/data)和 [Hugging Face 的访问说明](https://huggingface.co/docs/hub/datasets-gated)可供核对。

本实验的计算输入是全帧率的 `tracking-full`。它和每段只有 16 个采样帧的 `tracking` 属于不同版本。计算无需 `videos` 分支。原始追踪数据由 Hugging Face 分发，代码仓库无数据副本。请用本人令牌下载。

## 获批后下载

以下命令从代码根目录执行，适用于 macOS 或 Linux。建议使用独立的 Python 3.12 环境。首次执行 `hf auth login` 时，在本机按提示输入本人具备该数据集读取权限的[令牌](https://huggingface.co/settings/tokens)。令牌无需写入代码、邮件或命令参数。

```sh
python3 -m pip install -r requirements.txt
python3 -m pip install --upgrade huggingface_hub
hf auth login
export TRACKING_FULL="$PWD/data/SoccerNet-GAR/tracking-full"
```

若只想检查格式，下面的可选命令下载验证集和训练集元数据，约 984 MB。它从验证集检查最多 10 个片段，不执行模型训练。

```sh
python3 scripts/v2_probe_tracking_full.py --data-dir "$TRACKING_FULL" --download valid --probe --split valid --max-clips 10
```

完整复算需要 14 个输入文件，共 7,106,320,804 字节（约 7.11 GB）。其中有 8 个 TAR 分片、3 份事件元数据和 3 份分片清单。解包与 Spark 中间表需额外的本地磁盘空间。

```sh
python3 scripts/v2_probe_tracking_full.py --data-dir "$TRACKING_FULL" --download all
python3 scripts/v2_probe_tracking_full.py --data-dir "$TRACKING_FULL" --verify-only
```

下载程序按[实验所用清单](../scripts/v2_probe_tracking_full.py)核对相对路径和字节数。第二条命令只读本地文件，不联网，也不计算内容哈希。若发布方更新了文件，请先核实版本与差异。后续的建表、人工抽样复核、战术指标流批计算和传球预测分别见[战术分析与流批回放](v2-run.md)与[接球人预测](v2-pass-choice.md)。

## 无原始数据时的复核

查看实验报告、汇报及结果说明无需申请数据。可运行 `python3 -m pytest -q` 检查代码。核对接球人预测时，在 `model_metrics.csv` 选取 `receiver,test,all11,mlp`，用 `3,343` 和 `4,667` 分别除以 `6,288`，即可复核报告中的 **Top-1 命中率 53.16%** 和 **Top-2 命中率 74.22%**。重新生成这些预测才需要原始数据和训练过程。
