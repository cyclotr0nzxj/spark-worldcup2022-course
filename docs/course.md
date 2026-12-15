# 课程材料

[实验报告 PDF](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-report.pdf) · [汇报 PPTX](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/worldcup-spark-slides.pptx)

[下载校验清单](https://github.com/cyclotr0nzxj/spark-worldcup2022-course/releases/download/course-materials-v2/SHA256SUMS)

## 阅读指引

报告共 18 页。第 1–6 章介绍数据、Spark 批处理和流式回放。第 7–9 章分析球队打法、比赛走势和接球人预测。第 10 章分为“结论与贡献”和“局限与展望”两节。第 16 页列出参考文献、小组成员分工以及代码与数据的获取方式。

- **附录 A** 记录本机与 Colab 云端虚拟机配置，区分训练流程的总用时和逐次拟合耗时。
- **附录 B** 对照不同筛选条件下的球队分组，并说明 10 场测试赛中用于评价接球人排序的 6,288 脚传球如何选出。

## 复算入口

- [数据来源、授权、下载和校验](dataset.md)
- [批处理、历史回放与指标口径](v2-run.md)
- [接球人标签、特征与训练](v2-pass-choice.md)

仓库提供源码和测试。原始轨迹、模型权重、比赛画面由各自的授权渠道提供。测试可在没有原始数据的情况下运行。
