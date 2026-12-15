<div align="center">

# Spark World Cup 2022

**用 Spark 从 87,939 个追踪片段还原比赛走势，并预测下一脚传球的接球人。**

2022 卡塔尔世界杯 · 64 场比赛 · 32 支球队

[实验结果](#实验结果) · [快速开始](#快速开始) · [数据申请](docs/dataset.md) · [课程材料](docs/course.md)

**[实验报告 PDF](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-report.pdf)　·　[汇报 PPTX](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-slides.pptx)**

</div>

同一个追踪片段可以用来比较球队整场的推进与压迫，也可以缩小到出球前几帧，观察队友的位置和跑动。这个课程项目把两种尺度接在同一条 Spark 流程上，从片段存储、批处理和流式回放，一直做到 MLlib 接球人排序。

## 实验结果

| 实验 | 观察 |
| --- | --- |
| **紧凑表与逐帧表** | 在相同的 1,024 个片段上，紧凑表的三轮中位耗时为 **9.09 秒**，逐帧表为 **15.65 秒**。 |
| **历史文件流回放** | 模拟重复投递、迟到和检查点续跑，64 场比赛的 **6,912 个固定区间**最终计数与批处理一致。 |
| **出球前接球人排序** | 在 10 场留出比赛的 6,288 脚可判定传球上，神经网络首选命中 **53.16%**，前二命中 **74.22%**。 |

战术分析使用推进速度与压迫强度，768 个球队阶段中有 736 个具备两项有效观测。接球人排序以已知出球人和出球时刻为前提，决赛单独用于演示。追踪数据是围绕事件截取的片段，流式结果来自历史回放。

## 流程与代码

```mermaid
flowchart LR
    A["SoccerNet-GAR<br/>tracking-full"] --> B["Spark 紧凑表<br/>每个片段一行"]
    B --> C["Spark SQL<br/>推进与压迫统计"]
    B --> D["Structured Streaming<br/>比赛时间回放"]
    B --> E["MLlib<br/>出球前特征与接球人排序"]
    C <-->|按区间核对| D
```

| 从这里读 | 内容 |
| --- | --- |
| [批处理与历史回放](docs/v2-run.md) | 湖仓、战术指标、事件时间、水位线和检查点 |
| [接球人预测](docs/v2-pass-choice.md) | 样本筛选、按比赛划分、特征、模型和指标 |
| [Colab 探查笔记本](notebooks/colab_v2_step0_probe.ipynb) | 按发布方授权下载验证集并检查数据格式 |

## 快速开始

推荐 Python 3.12 和 JDK 17。以下测试使用仓库自带的样例，无需下载世界杯追踪数据。

```bash
git clone https://github.com/cyclotr0nzxj/spark-worldcup2022-course.git
cd spark-worldcup2022-course
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/v2_static.py --help
```

完整复算使用 SoccerNet-GAR 的 **`tracking-full`**，共 14 个文件，约 7.11 GB。请用本人 Hugging Face 账号向发布方申请访问，获批后按说明下载和校验。[数据来源、授权与下载](docs/dataset.md)

## 数据来源

SoccerNet-GAR 由 OpenSportsLab 发布。相关论文为 Karki 等的 *Pixels or Positions? Benchmarking Modalities in Group Activity Recognition*（2025）。轨迹和比赛素材按各自发布方的条款使用。[数据集](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR) · [论文](https://arxiv.org/abs/2511.12606)
