# 课程材料与报告阅读指引

[实验报告 PDF（18 页）](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-report.pdf) · [汇报 PPTX（29 页）](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-slides.pptx)

[下载校验清单（SHA256SUMS）](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/SHA256SUMS)

## 阅读指引

最新版实验报告为**《基于 Spark 的世界杯足球战术分析与传球预测——以 2022 年卡塔尔世界杯 64 场比赛为例》**，共 **18 页**，由周浩霆、林泽舟、田雨禾、张紫涵共同完成：

- **第 1–2 章（第 1–3 页）**：介绍实验背景、三大研究问题与总体流程（表 1），以及 SoccerNet-GAR `tracking-full` 数据来源、样本规模（表 2–3）和本地/云端实验环境（表 4）。
- **第 3–4 章（第 3–6 页）**：说明基于 Spark 的数据解析、紧凑存储、轨迹拼接与时间对齐，展示片段紧凑表与逐帧表的性能对比（表 5，耗时减少约 42%、0 MB Shuffle）；随后定义控球状态、推进速度与压迫强度，介绍多时间尺度分类（表 6–8）及基于 Structured Streaming 的动态更新流程（图 1）。
- **第 5 章（第 6–8 页）**：展示 32 支球队总体战术风格四象限分布（图 2），并结合阿根廷对克罗地亚半决赛（图 3）与阿根廷对法国决赛（图 4、表 9）分析不同比赛阶段的节奏与压迫变化。
- **第 6 章（第 9–13 页）**：介绍基于 Spark MLlib 的传球预测，涵盖按比赛划分的传球样本构建（表 10）、4 类 11 项特征工程（表 11）、逻辑回归与 11–16–2 MLP 训练与对比（图 5、表 12–13）、逐组增加与单组移除消融实验（表 14–15、图 6）、决赛第 36 分钟案例分析，以及传丢风险预测和逐帧回放/持球人识别拓展。
- **第 7 章（第 13–14 页）**：总结主要实验结论、Spark 技术应用体会以及实验不足与展望。
- **第 15 页**：列出 9 篇参考文献、四位小组成员分工以及代码与数据说明。
- **附录 A（第 16 页）**：记录本地 MacBook Air 与 Google Colab 云端虚拟机的完整软硬件及 Spark 作业运行配置（表 A1–A2）。
- **附录 B（第 16–17 页）**：分析比赛阶段观测条件、不同样本筛选条件下的球队分组敏感性（表 B1）及传球样本标注与评价范围。
- **附录 C（第 17–18 页）**：提供全量批处理 Shuffle 开销（表 C1）、64 场历史回放流批一致验证（表 C2）、逐帧推断耗时（表 C3）以及持球人识别误差对接球人预测的影响（表 C4）。

## 复算入口

- [数据来源、授权、下载和校验](dataset.md)
- [基于 Spark 的数据处理、战术指标与流批回放](v2-run.md)
- [基于 Spark MLlib 的接球人预测](v2-pass-choice.md)

本仓库提供完整源码与单元测试；原始追踪数据、模型权重与比赛画面由各自授权渠道提供。无需原始数据即可运行 `python3 -m pytest -q` 检查核心逻辑。
