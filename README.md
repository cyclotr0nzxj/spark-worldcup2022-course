# 世界杯追踪数据的 Spark 流批一体分析

《Spark 编程基础》课程实验。我们用 [SoccerNet-GAR](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR) 的 `tracking-full` 追踪数据，串起 64 场比赛、32 支球队和决赛第二球中的一脚传球。

**[课程材料说明](docs/course.md)** · [数据来源、授权与下载](docs/dataset.md) · [批处理与历史回放](docs/v2-run.md) · [接球人预测](docs/v2-pass-choice.md)

## 三个实验问题

| 问题 | Spark 实现 | 结果 |
| --- | --- | --- |
| 球和球员的轨迹怎样存，计算起来更快？ | 将一个事件片段放在一行，按批提取状态，跨片段时再按比赛与半场拼接 | 相同的 1,024 个片段，逐帧表和紧凑表的三轮中位耗时分别为 15.65 秒和 9.09 秒 |
| 片段重复、迟到或中途重启，比赛走势还一致吗？ | Structured Streaming 按比赛时钟回放文件，维护半场状态，和 Spark SQL 的批处理结果逐键核对 | 64 场共 6,912 个固定区间，最终计数一致。768 个球队阶段中，736 个可同时计算推进速度和压迫强度 |
| 给定出球人和出球时刻，能提前判断球传给谁吗？ | 取出球前第 15 至第 6 帧的观测，用 MLlib 训练逻辑回归和单隐层神经网络 | 10 场测试赛中有 6,288 脚传球的接球人明确。神经网络首选命中 3,343 脚，前二命中 4,667 脚 |

追踪片段围绕事件采集，覆盖并不连续。球队按全届常规时间汇总，阶段按每 15 分钟计算。决赛单列演示，不参与训练、校准或测试。模拟回放没有测量现场转播的端到端延迟。

## 从哪里开始

- **材料与复现范围**　[课程材料说明](docs/course.md)列出了报告、汇报和复算所需的文件。
- **复算比赛走势**　[scripts/v2_static.py](scripts/v2_static.py) 调用 [湖仓](src/v2_lakehouse/)、[计算引擎](src/v2_engine/)和[制图程序](src/v2_dashboard/)。按[运行说明](docs/v2-run.md)设置授权数据、工作目录和 Spark 资源。
- **复算接球人排名**　[特征清单](scripts/v2_pass_direct_design.py)与[训练程序](scripts/v2_pass_direct_fit.py)对应报告第 9 章。[分组与指标说明](docs/v2-pass-choice.md)列出从筛选到评分的命令。

在仓库根目录可先做本地检查。推荐 Python 3.12 和 JDK 17。

```sh
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/v2_static.py --help
```

## 数据与版本

本仓库提供课程项目的计算代码、测试和复算文档。追踪数据由 SoccerNet 审核授权，并通过 Hugging Face 下载。

公开代码以课程验收时的版本为准。本地生成的文件请保存到 `work/`。
