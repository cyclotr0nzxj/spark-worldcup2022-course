# 基于 Spark 的数据处理、战术指标与流批回放

本页对应最新版实验报告《基于 Spark 的世界杯足球战术分析与传球预测》的**第 3–5 章与附录 B–C**（阅读指引见[课程材料](course.md)），说明如何从 87,939 个原始追踪片段构建紧凑轨迹表、计算**推进速度**与**压迫强度**、划分 32 支球队与比赛阶段战术风格，并完成 Structured Streaming 历史回放与流批一致性核验。按比赛时钟模拟的有状态查询在 Spark 内维护半场状态；课堂视频使用的文件回放由 Spark 去重后在 Python 中汇总，两者是独立运行。

## 三个模块

| 模块 | 入口和实现 | 接口 |
|---|---|---|
| 湖仓 | `src/v2_lakehouse/compact.py`、`spark_job.py` | `clips_compact.parquet` 为一个逻辑表（47 个 Parquet 数据文件）。按 `split, sample_id` 唯一，每行最多 144 个帧位 |
| 计算引擎 | `src/v2_engine/contact.py`、`possession.py`、`phase.py`、`fixed_trends.py`、`phase_stream.py`、`period_state.py` | 从连续可信的帧识别控球段与施压事件。批处理按分钟保存可加量，流处理按比赛和半场维护状态，输出分时快照 |
| 看板 | `src/v2_engine/match_updates.py` 读取已提交快照。`src/v2_dashboard/` 读取静态结果和快照 | `derived/*.csv`、`derived/*.json` 可单独使用。制图和编码不需要重新启动 Spark |

`action_lab.py` 和 `motifs.py` 调用已经过抽样复核的动作计算内核。沿用的底层代码还计算其他中间量。球队和阶段分组只使用推进速度与压迫强度，九类动作作为单独统计。

## 运行环境

完整复算使用本机磁盘、Python 3.12、JDK 17、PySpark 4.1.2。原始片段动作证据来自 3.5.10 的任务，4.1.2 用于 Arrow 状态提取、固定区间和流式实验（完整配置见报告第 2.3 节与附录 A）。渲染需要 Node.js、Chrome 和本机 FFmpeg / FFprobe。图表用本机中文字体以及 [flag-icons](https://github.com/lipis/flag-icons) 的平面 SVG（MIT）。Chrome 可用 `CHROME_EXE` 指定路径。

```sh
python3 -m pip install -r requirements.txt
python3 -m pytest -q tests/test_v2*.py
python3 scripts/v2_static.py --help
```

在独立目录安装 Node 依赖，避免修改仓库依赖文件。`WORK_DIR` 指向本机可写目录，`RUN_ID` 为本次输出名。`DATA_DIR` 指向含 `clips_compact.parquet` 的目录。资源由 `SPARK_MASTER`、`SPARK_DRIVER_MEMORY`、`SPARK_SHUFFLE_PARTITIONS`、`SPARK_ARROW_ROWS` 和 `ROCKS_MEMORY_MB` 配置。`PYSPARK_PYTHON` 应与本次 Python 环境一致。以下命令假设位于代码根目录。

```sh
export WORK_DIR="${WORK_DIR:-$PWD/work}"
export RUN_ID="${RUN_ID:-v2_$(date +%Y%m%d_%H%M%S)}"
export PYSPARK_PYTHON="$(command -v python3)"
export SPARK_LOCAL_IP=127.0.0.1
npm install --prefix "$WORK_DIR/v2-render" --ignore-scripts --no-fund --no-audit playwright@1.62.1 flag-icons@7.3.2
export NODE_PATH="$WORK_DIR/v2-render/node_modules"
```

### 两种输入方式

首次复算可从[数据来源与下载说明](dataset.md)开始。下载后，`TRACKING_FULL` 应指向包含 `train/`、`valid/`、`test/` 的目录。

1. **已有授权的中间表**。将 `BASE_RUN` 指向同一批片段生成的上游运行目录。需要其 `parquet/`、`checks/`、`logs/`、`run_manifest.json` 和 `scratch/control_minutes.parquet`。这次交付采用这一方式。程序按文件散列校验上游证据，原始输入只读。
2. **重新计算**。若没有紧凑表，先令 `DATA_DIR` 指向授权的 `tracking-full` 目录，执行 `python3 scripts/v2_static.py lakehouse`，再把 `DATA_DIR` 设为 `$WORK_DIR/runs/$RUN_ID`。已有紧凑表则直接使用。以下命令产生上游表。

### 九类动作的抽样复核

两种路径都要设置 `GATE0` 和 `GATES`。已有同一内核与抽样记录时，将前者指向探查 JSON，后者指向含 `gate1-samples.json` 与 `gate1-review.json` 的目录，直接运行 `python3 scripts/v2_static.py check-gates`。从原始数据准备时，`TRACKING_FULL` 指向授权的 `tracking-full` 目录，需包含完整验证集及定位决赛的训练集元数据。

```sh
export GATE0="$WORK_DIR/runs/$RUN_ID/gate0.json"
export GATES="$WORK_DIR/runs/$RUN_ID/gate1"
mkdir -p "$WORK_DIR/runs/$RUN_ID"
python3 scripts/v2_probe_tracking_full.py --data-dir "$TRACKING_FULL" --probe --split valid --max-clips 200 --report-json "$GATE0"
python3 scripts/v2_gate1.py --data-dir "$TRACKING_FULL" --out "$GATES"
```

第二条脚本会新建目录，读取全部 12,091 个验证片段，按固定种子为三类破线传球和六类无球跑动各抽取至多四个候选。打开 `$GATES/gate1-review.html`，逐帧核对动作并填写复核人，导出 `gate1-review.json` 放入该目录。候选清单不含人工结论。复用签署记录前，应核对类别、样本 ID、内核指纹和速度半窗。每类至少三个样本获认可才可继续。核验记录及包含坐标的本地页面均留在授权环境。

```sh
python3 scripts/v2_static.py check-gates
```

### 上游计算

```sh
# 仅重新计算上游时执行
unset BASE_RUN
for step in actions control metrics events interfaces layouts
do
    python3 scripts/v2_static.py "$step" || break
done
```

`metrics` 默认以 `mapInArrow` 调用片段计算函数。若复现报告中原作业的提取方式，运行前设置 `export V2_EVIDENCE_METHOD=arrow_udf`。核验脚本从事件日志读取实际作业组，和记录的提取方法核对。`interfaces` 为布局实验生成同样的 1,024 个片段。`layouts` 用同样的输出校验比较片段紧凑表与逐帧表（报告第 3.4 节表 5：三轮耗时中位数 9.09 秒 vs 15.65 秒，减少约 42%）。每次从头计算使用新运行目录，以免把旧的 Spark 输出或检查点计入新任务。

### 批处理、回放和图形

```sh
for step in verify-input fixed tables figures replay updates motion audit
do
    python3 scripts/v2_static.py "$step" || break
done
```

- `fixed` 使用 Spark SQL 的 `explode` 和 `groupBy` 一次生成 3、5、15 分钟固定区间。5 分钟留作数值对照，3 分钟绘柱（比赛走势），15 分钟定阶段（战术分类）。每种宽度在每半场独立分格。
- `replay` 按片段末帧可用时刻投放预提取的 `trace`。64 场共用一条 Structured Streaming 查询，每批一个文件，32 批覆盖两个半场。每半场有 15 次更新和一次收尾，补时进入观测核对，固定区间仍截止半场第 45 分钟。
- `updates` 读取两场案例的快照，核对逐批可用片段、进球、柱和阶段，输出 `derived/stream_ledger.csv` 与两份 `*_ticks.json`。`motion` 据此渲染两个 MP4。`audit` 汇总任务日志、检查物理计划、逐批解码比对视频，写入 `checks/data_quality_report.json` 和 `run_manifest.json`。
- 决赛第二球的转播对照另见[基于 Spark MLlib 的接球人预测](v2-pass-choice.md)。FFmpeg 在本机解码，Spark 只处理追踪数据。

### Spark 在回放中计算什么

1. 文件由历史片段按比赛时间编排。延后到达的片段保留原事件时间。每场每批加一个时钟标记，即使没有触球也会更新。两个半场的模拟时钟相隔两小时，避免补时与下半场混在一起。
2. 事件时间水位设为 20 分钟。`dropDuplicatesWithinWatermark` 按 `split, sample_id` 去重。第 4 批提交后，查询停止并从同一个检查点恢复。额外投放的重复、超时探针和时钟标记均不计作真实比赛观测。
3. Spark 按 `game_id, period` 重新分区。`applyInPandasWithState` 在执行端保存本半场已接收的片段证据，每批对当前前缀重新拼接源帧、识别控球和施压，并修订已经显示的柱与阶段。状态以压缩 Arrow 格式写入 RocksDB。收到半场结束标记时输出最终分钟表并清除这一组的状态。上半场关闭后不再接收该半场的修订。
4. 结果按 `game_id, period, wave` 追加到本次运行的 `scratch/clock_*/updates`。驱动端事后核对全部快照和批表，从中选两场给看板。详见 `checks/replay_64.json`、`checks/clock_comparison.json` 和 `checks/physical/`（对应报告附录 C.2）。

这次实验验证历史文件回放、检查点续跑与同口径一致性（6,912 个固定区间计数与批处理一致）。水位对整条查询生效，64 个比赛时钟同步推进。单批工作量随半场片段积累而增加。单机回放结果不能给出直播延迟或并发容量上限。零 Shuffle 只指片段内特征提取，按比赛重分区、去重和区间聚合均单独计量（见报告附录 C.1 表 C1）。

## 数据口径

推进速度参考 Opta 的 Direct Speed，定义为 `gain_m / tracked_s`，回传保留负值。压迫强度参考 StatsBomb 对 Pressures 的说明，定义为 `60 * presses / opponent_s`，只在对手持球且可判断防守状态时累计分母。区间先汇总分子和分母，再重新计算比值。`speed_ok`、`press_ok` 为观测门槛，非正柱值与不合格柱在图中留白。`eligible` 表示两项同时合格。

3 分钟走势至少需要 18 秒有球观测或 12 秒有效对手控球观测，两项分别判断。5 和 15 分钟阶段对应 30 秒、20 秒。推进速度还要求至少三段控球开始。压迫强度还要求双方可见性较低的一方达到 0.5，按半场计算，回放中仅使用截至当批的观测（见报告表 7）。

静态阶段分类取剔除决赛 12 个有效阶段后的 724 个参照阶段中位数（`0.8415 m/s`、`10.9359 次/min`）。半决赛回放取此前 60 场，决赛回放取此前 63 场，另外 62 场用统一的 63 场回顾性参照。核验时用相同参照重算标签，跨参照差异单独记数。

阶段表 `code` 从 0 到 3 依次为快推进与高压迫、快推进与低压迫、慢推进与高压迫、慢推进与低压迫；`-1` 代表观测不足。球队总图按各队全部常规时间合计后重新计算两项比率，使用 32 队中位数（`0.8129 m/s`、`10.7917 次/min`）划分。国旗引线末端为原值，显示精度不参与分类。

阶段能否判型与球队整届累计分开处理。主图保留所有 768 个球队阶段的可加量，包括四个低可见性下半场。`checks/team_sensitivity.json`（对应报告附录 B.2 表 B1）另列剔除整场、剔除半场、仅取可判阶段、分指标筛选的结果，并分别比较沿用原中位数与重新计算中位数时的变化。该文件不参与绘图。

## 文件核验

用 `python3 scripts/v2_check_handoff.py "$BASE_KIT"` 可核对早期比赛分析包。脚本只用 Python 标准库。课程材料与校验清单见[课程材料说明](course.md)，离线校验不会触发原始数据重算。
