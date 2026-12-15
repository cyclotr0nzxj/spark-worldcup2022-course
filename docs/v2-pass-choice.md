# 出球前能否判断哪名队友会接球？

本章沿用[比赛走势与战术阶段分析](v2-run.md)的追踪表，从第 36 分钟阿根廷第二球切入。先给定出球人和传球时刻，检验球员移动能否在站位、防守压力之外改善接球人预测。用实际接球人评价，无法从这些标签推断传丢时的目标队友，也无法判断哪种传球最优。

本页对应[实验报告第 9 章与汇报第 21–24 页](course.md)。仓库以 `pass_direct` 系列为本章入口，训练特征和顺序由 [v2_pass_direct_design.py](../scripts/v2_pass_direct_design.py) 定义。上游模块会计算额外的中间量，模型只读取列清单指定的输入。

## 从片段到样本

从 64 场比赛的 87,939 个事件片段中取上下半场各前 45 分钟的 51,519 脚普通传球。去除球源不可靠、出球人不明或重复等记录后，48,096 脚有可用输入。按比赛、半场和源帧拼接重叠窗口，核对连续轨迹上的下一次触球、事件身份及球衣号码。跨窗口找到 3,908 脚结果，其中 2,146 脚可确认接球人。转播仅用于案例对照。

| 用途 | 比赛 | 输入可用 | 结果明确 | 本方直接接到且号码明确 |
|---|---:|---:|---:|---:|
| 训练 | 44 | 33,190 | 31,727 | 27,047 |
| 验证与校准 | 9 | 6,606 | 6,335 | 5,394 |
| 测试 | 10 | 7,633 | 7,304 | 6,288 |
| 决赛演示 | 1 | 667 | 643 | 527 |
| 合计 | 64 | 48,096 | 46,009 | 39,256 |

每场比赛只进入一个分组，以 `fold` 为准。3 列传球数逐列包含后列。本方另一人直接接到 39,508 脚，其中 252 脚号码不明。对手先控、出界或先形成争抢共 6,501 脚，合并为本方未直接接到。另有 2,087 脚证据不足，保留未知，不进训练与评价。接球人排名只用最右列。

## 十名队友如何排序

取出球前第 15 帧至第 6 帧的默认坐标，统一进攻方向。末帧比出球早约 0.2 秒。每脚传球对应十名候选队友，共用同一组评分参数。出球后的球路和实际接球事件只用于标签与复盘。

| 特征组 | 该步新增的输入 | 累计项数 |
|---|---|---:|
| 空间位置 | 与出球人的距离、沿进攻方向的位置差、是否为守门员 | 3 |
| 防守压力 | 接球空间、拦截情况、相对防线位置 | 6 |
| 球员移动 | 出球人移动方向与候选方向的一致程度、队友速度、队友沿两人连线接近或远离的速度、接球空间变化率 | 10 |
| 来球方向 | 过去的球速方向与预计接应方向的一致程度 | 11 |

接球空间取最近对手的距离。空间变化率取十帧首尾的距离差除以时间，最近的对手可能改变。拦截情况用对手到两人当前连线的最小有效垂距近似，不能代表真实球路。相对防线位置以进攻方向上第二深的对手为参照。预计接应方向仅按队友过去的速度外推半秒。

Spark 通过 Arrow 批量提取特征。各步分别用训练集标准化，拟合 Spark MLlib 逻辑回归和单隐层神经网络。神经网络含 16 个隐藏单元，取随机种子 17、29、43 的平均得分。在验证集校准得分尺度，用 Softmax 把十人得分转成条件概率。七种接球设定和一种辅助设定各训练四次，共 32 次拟合。

模型在 Google Colab 分配的 Linux 云端虚拟机上训练。该实例提供 2 个逻辑 CPU 核心，未使用 GPU。Spark 4.1.2 使用 `local[2]`，Driver 内存设为 4 GB，Shuffle 分区数为 4。CPU 型号和云机总内存未记录。含 32 次拟合的训练流程共耗时 515.8 秒，其中逐次拟合和校验计时合计 492.2 秒。运行记录与软件版本见报告第 2.3 节、附录 A 和[附件索引](course.md)。

## 消融实验

对同一批 6,288 脚测试传球，分别统计实际接球人排第一和排在前两名的比例。表内每格依次为首选命中率和前二命中率。

| 按顺序累加特征 | 逻辑回归 | 单隐层神经网络 |
|---|---:|---:|
| 空间位置 | 29.50% / 51.78% | 32.06% / 53.85% |
| 加入防守压力 | 37.09% / 60.67% | 40.51% / 63.12% |
| 加入球员移动 | 48.82% / 71.69% | 52.51% / 73.70% |
| 加入来球方向 | 48.98% / 71.64% | **53.16% / 74.22%** |

神经网络分别选对 3,343 脚和 4,667 脚。按未取整数值计算，加入球员移动提高 12.01 和 10.58 个百分点。增量依赖加入顺序。从完整模型单独移除球员移动，首选命中率下降 8.21 个百分点。最后加入来球方向只提高 0.65 和 0.52 个百分点，9 场验证赛中有 7 场概率平方误差下降，因此保留。

辅助模型用每脚球的 11 项局面信息估计本方未直接接到球的概率 `q`，包括出球人的场上位置、周围支援和压力、人球状态。给定本方接到球时，某名队友的条件概率为 `rᵢ`。回放展示 `(1 − q) × rᵢ`，十人概率与 `q` 合计为 1。这个缩放保持队友排序。图 6 下栏的传丢提示仅在 7,304 脚结果明确的测试传球上使用验证集按 F1 选定的 18% 提示阈值。精确率为 571/1,921，召回率为 571/992。阈值不参与接球人排名或概率计算。

## 从比赛走势回到一脚球

决赛第二球的第 4 脚，9 号出球前，若本方接到球，10 号与 20 号的条件概率分别为 36.0% 和 34.9%。计入传丢风险后，两人的概率分别为 26.4% 和 25.6%。10 号接球空间更大，20 号前插更快，实际由 20 号接球。两人的差距不到一个百分点。决赛只作示例。

Spark 负责批量特征和训练。单场回放由常驻进程载入导出权重，每次更新最近十帧，避免逐帧触发 Spark 文件微批。对 369 帧按每秒 29.97 帧回放五遍，含调度等待的第 95 百分位为 16.01 毫秒，1,845 帧中有 17 帧超过 33.37 毫秒。该计时只覆盖本地追踪包到预测结果，未包含采集、网络、解码与显示。

## 复核与复现

在仓库根目录运行 `python3 scripts/v2_check_pass_addon.py "$PASS_KIT"` 可用标准库核对原交接包的文件、样本与模型参数。终稿的核验方法另见[文件索引](course.md)。

全量重建需要已授权的 `tracking-full`，在仓库根目录按[运行说明](v2-run.md)安装 `requirements.txt` 并配置 Java 17、Spark 和本地磁盘。`$DATA_DIR/clips_compact.parquet` 为紧凑表目录，每个分片只含一个数据划分，划分内按 `sample_id` 递增且同场连续。`TRACKING_FULL` 下需有 `train`、`valid`、`test` 及其元数据和分片，单独的验证集可用 `TRACKING_VALID` 指定包含 `valid` 的上级目录。使用新的运行目录，`ADD` 与上游目录分开。请勿在挂载云盘上执行 Spark Shuffle。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export PYSPARK_PYTHON="$(command -v python3)"
export WORK_DIR="${WORK_DIR:-$PWD/work}" RUN_ID="${RUN_ID:-pass_base}"
export ADD="${ADD:-$WORK_DIR/runs/${RUN_ID}_forecast}"
python3 -m v2_engine.pass_events
python3 -m v2_engine.pass_labels valid train test
export FEATURE_TABLE=pass_features PASS_DAEMON=true
python3 -m v2_engine.pass_features
python3 -m v2_engine.pass_features --reference valid train test
python3 -m v2_engine.pass_checks --spark
python3 -m v2_engine.pass_panel
python3 -m v2_engine.pass_direct_recover inspect
python3 -m v2_engine.pass_direct_short
python3 -m scripts.v2_pass_direct_inputs
python3 -m v2_engine.pass_direct
python3 -m v2_engine.pass_direct_audit
python3 -m scripts.v2_pass_direct_fit
python3 -m v2_engine.pass_direct_score
python3 -m scripts.v2_pass_direct_direction
python3 -m scripts.v2_pass_direct_alerts
python3 -m scripts.v2_pass_direct_inputs --tactics
python3 -m v2_dashboard.pass_direct_data
python3 -m v2_engine.pass_direct_live --parity
node scripts/v2_pass_direct_stream.cjs 5
python3 -m scripts.v2_pass_direct_microbatch
```

`$ADD/derived/cohorts.csv` 记录各分组样本量，`ablation.csv` 记录逐组加入特征的四组结果，`predicted_options.csv` 保存测试与决赛逐球结果，`figure_data.json` 供制图。模型参数在 `$ADD/models`。本地核验输入、模型和时钟的记录在 `$ADD/checks`。重跑计时会随机器负载变化。

需要用新数据重绘三张接球人图时，安装 Node.js、Playwright、Chrome 及苹方字体，在设置好 `NODE_PATH` 的终端中执行下列命令。课堂展示使用同一次实验生成的结果图。

```bash
node scripts/v2_pass_direct_print.cjs "$ADD/derived/figure_data.json" "$ADD/export"
```

可选的 40 秒对照视频需要 FFmpeg、FFprobe 和已授权的转播片段。`GAR_VIDEO_DIR` 下放置 `videos/train/metadata.parquet` 及 `train_021699.mp4`、`train_021701.mp4`、`train_021703.mp4`、`train_021704.mp4`。依次执行 `python3 -m v2_dashboard.pass_video`、`python3 -m v2_dashboard.pass_direct_film --render`、`python3 -m scripts.v2_pass_direct_movie_check`。视频只在本地处理。
