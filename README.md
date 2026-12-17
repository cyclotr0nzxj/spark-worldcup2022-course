<div align="center">

# ⚽ Spark World Cup 2022

### 基于 Spark 的世界杯足球战术分析与传球预测
*——以 2022 年卡塔尔世界杯 64 场比赛为例*

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5%20%7C%204.1-E25A1C?style=flat-square&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/SoccerNet--GAR-tracking--full-1E8E5A?style=flat-square)](docs/dataset.md)
[![Scale](https://img.shields.io/badge/64%20Matches-87%2C939%20Clips-1F3A5F?style=flat-square)](#-报告章节与数据规模速览)
[![MLlib MLP](https://img.shields.io/badge/MLP%20Receiver-Top--1%2053.16%25%20%7C%20Top--2%2074.22%25-6F42C1?style=flat-square)](docs/v2-pass-choice.md)

<br/>

**[📄 实验报告 PDF（18 页）](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-report.pdf)** · **[📊 课堂汇报 PPTX（29 页）](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-slides.pptx)** · **[🚀 快速开始](#快速开始)** · **[✨ 核心发现](#研究问题与核心发现)** · **[🏗️ 系统架构](#总体架构与-spark-技术栈)** · **[📚 文档导航](#文档导航与仓库结构)**

</div>

---

> 控球率、传球次数和射门次数很难完整描述足球比赛中的攻防过程。本项目以 **2022 年卡塔尔世界杯全部 64 场比赛、32 支球队的 87,939 个 30fps 追踪片段**（去重后 **7,049,779** 个源帧）为数据基础，使用 **Apache Spark** 完整打通「数据清洗与紧凑存储 → 多时间尺度战术分析与流批一致回放 → Spark MLlib 出球前接球人预测与特征消融」端到端流水线。

---

## ✨ 研究问题与核心发现

本项目围绕足球比赛中的战术表现与传球行为展开，重点回答三个核心研究问题：

1. **不同球队的战术风格存在哪些差异？** —— 通过**推进速度（m/s）**与**压迫强度（次/min）**从有球进攻与无球防守两个维度划分 32 支球队的四象限战术风格。
2. **球队的战术特征如何随比赛进程发生变化？** —— 结合半决赛与决赛，利用 **3 分钟走势**与 **15 分钟阶段**两种时间尺度揭示总体均值掩盖的局部节奏切换。
3. **能否根据出球前的球员轨迹预测接球人？** —— 在已知出球人和出球时刻的条件下，仅使用出球前第 15–6 帧（约早于出球 0.2 s）的轨迹特征，对比逻辑回归与多层感知机（MLP），并通过消融实验量化各类信息的贡献。

| 维度 | 核心实验结论 | 报告位置 |
| --- | --- | --- |
| **片段紧凑表存储优化** | 相同 1,024 个片段，片段紧凑表三轮中位耗时 **9.09 s**（**0 MB Shuffle**），较逐帧表 **15.65 s**（31.98 MB Shuffle）耗时减少约 **42%** | 第 3.4 节 · 表 5 |
| **Structured Streaming 流批一致** | 64 场 32 批历史回放（含 128 条重复、124 条迟到与检查点续跑），**6,912 个固定区间**最终计数与批处理完全一致（最大绝对误差 `1.14 × 10⁻¹³`） | 第 4.5 节 · 附录 C.2 |
| **32 队战术风格与阶段变化** | 32 队四象限分布为 10 / 6 / 6 / 10（西班牙 17.8 次/min、德国 15.1 次/min；阿根廷 0.58 m/s vs 法国 0.91 m/s）；半决赛第 30–45 分钟推进速度分化至 **2.61 vs 0.16 m/s**；决赛法国中场前后压迫强度由 **8.7 次/min** 跃升至 **20.4 次/min** | 第 5 章 · 图 2–4 · 表 9 |
| **MLlib 接球人预测与特征消融** | 在 10 场留出测试赛 **6,288 脚**传球上，11–16–2 MLP 达到 **Top-1 53.16%**（3,343 脚）/ **Top-2 74.22%**（4,667 脚），较逻辑回归提升 **+4.18 / +2.58 pp**；加入**球员移动特征**使 Top-1 净增 **+12.01 个百分点**（+755 脚） | 第 6 章 · 表 13–15 · 图 6 |

### 接球人预测模型对比与特征消融（6,288 脚留出测试传球）

| 逐组增加特征 | 特征数 | 逻辑回归 Top-1 | 逻辑回归 Top-2 | **MLP Top-1** | **MLP Top-2** |
| --- | ---: | ---: | ---: | ---: | ---: |
| 空间位置（距离、向前距离、是否门将） | 3 | 29.50% | 51.78% | 32.06% | 53.85% |
| + 防守压力（接球空间、拦截情况、相对防线） | 6 | 37.09% | 60.67% | 40.51% | 63.12% |
| + **球员移动**（出球方向、速度、接近/远离、空间变化） | 10 | 48.82% | 71.69% | **52.51%**（+12.01 pp） | 73.70% |
| + 来球方向（来球方向与预计接应方向一致程度） | 11 | 48.98% | 71.64% | **53.16%** | **74.22%** |

> **单组移除验证（表 15）**：在完整 11 项特征基础上分别移除空间位置、防守压力、球员移动，MLP Top-1 命中率依次降至 `45.77%`、`48.12%`、`44.96%`（移除球员移动少命中 516 脚，下降 **8.21 个百分点**）。决赛第 36 分钟阿根廷第二球 5 脚传球中，模型取得 **Top-1 3/5、Top-2 4/5**；若保留出球时刻并改由程序自动识别持球人（6,154/6,288 正确），Top-1 / Top-2 为 **52.23% / 72.87%**。

---

## 🏗️ 总体架构与 Spark 技术栈

```mermaid
flowchart LR
    RAW["SoccerNet-GAR<br/>tracking-full<br/>8 TAR · 87,939 片段"] --> LAKE["数据准备与紧凑湖仓<br/>RDD mapPartitions · Spark SQL<br/>Parquet 片段紧凑表（47 文件）"]
    LAKE --> TAC["战术指标批处理<br/>DataFrame · mapInArrow<br/>3 分钟走势 & 15 分钟阶段"]
    LAKE --> STR["比赛动态更新<br/>Structured Streaming<br/>去重 · 水位线 · 检查点续跑"]
    LAKE --> ML["MLlib 传球预测<br/>mapInArrow 11 项特征<br/>逻辑回归 / 11-16-2 MLP"]
    TAC <-->|6,912 固定区间核对| STR
    ML --> LIVE["传丢风险预测 &<br/>本地常驻逐帧回放（0.44 ms）"]
```

| 实验环节 | 主要 Spark 组件与方法 | 核心产出 |
| --- | --- | --- |
| **数据准备** | `RDD`（`mapPartitions`）、`Spark SQL`、`Parquet` | 统一紧凑轨迹表（每片段一行、≤ 144 帧位） |
| **战术指标计算** | `DataFrame`、`mapInArrow`、分组汇总 | 32 队四象限推进速度、压迫强度及多尺度阶段指标 |
| **比赛动态更新** | `Structured Streaming`（水位线、去重、检查点、有状态更新） | 64 场历史回放与流批逐项核验 |
| **传球预测** | `Spark MLlib`（逻辑回归、MLP）、`mapInArrow` | 接球人排序、特征消融、传丢风险与逐帧推断 |

---

## 🚀 快速开始

### 1. 无需原始数据的本地快速验证

推荐 **Python 3.12** 和 **JDK 17**。以下测试使用仓库自带样例，无需下载 7.11 GB 世界杯追踪数据即可验证全部核心模块：

```bash
git clone https://github.com/cyclotr0nzxj/spark-worldcup2022-course.git
cd spark-worldcup2022-course
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/v2_static.py --help
```

### 2. 完整复算（SoccerNet-GAR `tracking-full`）

完整复算使用 OpenSportsLab 发布的 **`tracking-full`**（14 个文件，约 7.11 GB）。请使用本人 Hugging Face 账号向发布方申请访问权限，获批后按说明下载、校验并依次复现流批分析与接球人模型：

- **[数据来源、授权与下载说明](docs/dataset.md)**（含验证集探查与全量文件校验）
- **[Colab Gate 0 探查笔记本](notebooks/colab_v2_step0_probe.ipynb)**（按发布方授权下载验证集并检查数据格式）

---

## 📚 文档导航与仓库结构

| 文档 | 内容 |
| --- | --- |
| [课程材料与报告阅读指引](docs/course.md) | 18 页实验报告、29 页课堂汇报下载、SHA-256 校验与章节索引 |
| [数据来源、授权与下载](docs/dataset.md) | SoccerNet-GAR `tracking-full` 申请流程、下载校验与无数据复核方法 |
| [战术分析与流批回放说明](docs/v2-run.md) | 紧凑湖仓、推进速度/压迫强度口径、多尺度阶段与 Structured Streaming 复现 |
| [基于 Spark MLlib 的接球人预测](docs/v2-pass-choice.md) | 传球样本构建、11 项特征工程、LR/MLP 训练、消融实验与逐帧回放 |

```text
├── configs/              # 球队映射表与 12×8 xT 网格配置
├── docs/                 # 报告阅读指引、数据申请、流批与 MLlib 复现说明
├── notebooks/            # Google Colab Gate 0 数据探查笔记本
├── scripts/              # 探查、流批主流程、MLlib 训练与绘图入口脚本
├── src/
│   ├── v2_lakehouse/     # 原始分片解析与 Parquet 紧凑表构建
│   ├── v2_engine/        # 控球/施压识别、多尺度指标、Structured Streaming、接球人模型与回放
│   ├── v2_dashboard/     # 静态图、比赛走势与决赛传球案例渲染
│   └── p0_etl/, p1_physics/  # 共享解析与物理核基线
└── tests/                # 无需原始数据即可运行的单元测试
```

---

<details>
<summary><b>📖 报告章节与数据规模速览（18 页 · 7 章 + 附录 A–C）</b></summary>

### 报告目录索引
- **第 1 章 实验背景与目的**（p.1–2）：实验背景、三个核心研究问题、实验总体流程与 Spark 组件映射（表 1）
- **第 2 章 实验数据与环境**（p.2–3）：SoccerNet-GAR `tracking-full` 来源、字段用途与样本量（表 2–3）、本地与 Colab 环境（表 4）
- **第 3 章 基于 Spark 的数据处理**（p.3–4）：Parquet 紧凑存储、Arrow 批处理清洗、轨迹拼接与时间对齐、存储布局性能对比（表 5）
- **第 4 章 足球战术指标构建**（p.4–6）：控球识别（表 6）、推进速度、压迫强度、多时间尺度与分类分界值（表 7–8）、批处理与动态更新流程（图 1）
- **第 5 章 世界杯足球战术分析**（p.6–8）：32 队总体战术风格（图 2）、阿根廷 vs 克罗地亚半决赛（图 3）、阿根廷 vs 法国决赛（图 4、表 9）
- **第 6 章 基于 Spark MLlib 的传球预测**（p.9–13）：样本构建（表 10）、11 项特征（表 11）、LR/MLP 训练流程（图 5、表 12）、模型对比与双消融（表 13–15、图 6）、决赛第 36 分钟案例、传丢风险与逐帧回放/持球人识别
- **第 7 章 实验总结与展望**（p.13–14）：主要实验结论、Spark 技术应用总结、实验不足与展望
- **第 15 页**：参考文献（9 篇）、小组成员分工、代码与数据说明
- **附录 A–C**（p.16–18）：实验软硬件与 Spark 运行配置（表 A1–A2）、样本筛选与敏感性分析（表 B1）、全量 Shuffle / 历史回放对照 / 逐帧推断耗时 / 持球人识别误差补充实验（表 C1–C4）

### 数据与样本规模（报告表 3 & 表 10）
| 统计对象 | 数量 | 说明 |
| --- | ---: | --- |
| 原始事件片段 | 87,939 | 64 场、32 队，保留唯一片段标识 |
| 上、下半场片段 | 86,634 | 包含补时，先在半场内恢复观测顺序（另有 1,305 加时片段不纳入统计） |
| 去重后的源帧 | 7,049,779 | 按比赛、半场、原始帧号去重（其中 6,382,867 帧可观测到球） |
| 球队分钟 / 球队阶段 | 11,520 / 768 | 每队每场两个 45 分钟半场、6 段 15 分钟阶段（736 阶段双指标有效） |
| 传球样本（接球人明确） | 39,256 脚 | 训练 44 场 27,047 · 验证 9 场 5,394 · 测试 10 场 6,288 · 决赛演示 1 场 527 |

</details>

---

## 👥 小组成员分工

| 成员 | 主要职责 |
| --- | --- |
| **周浩霆** | 负责原始分片解析、样本筛选、数据质量校验和紧凑表构建 |
| **林泽舟** | 负责控球与施压识别、战术指标汇总、流式回放及流批结果核验 |
| **田雨禾** | 负责传球样本标注、特征提取、接球人预测模型训练与消融实验 |
| **张紫涵** | 负责球队风格分类、比赛阶段与传球案例分析，制作图表和视频 |

## 📜 数据来源与参考文献

- **SoccerNet-GAR (`tracking-full`)**：由 OpenSportsLab 发布，本仓库不含原始追踪数据副本；轨迹与比赛素材请按各自发布方条款申请和使用。[数据集主页](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR) · [论文 arXiv:2511.12606](https://arxiv.org/abs/2511.12606)
- **接球人预测参考**：Honda Y, Kawakami R, Yoshihashi R, et al. *Pass Receiver Prediction in Soccer Using Video and Players' Trajectories*, CVPRW 2022, 3502–3511.
- **国旗图标**：来自 [flag-icons](https://github.com/lipis/flag-icons)（MIT License）。
