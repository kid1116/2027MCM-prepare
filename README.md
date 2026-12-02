# 2027 MCM/ICM 备赛工作区

本仓库用于准备 2027 年美国大学生数学建模竞赛（Mathematical Contest in Modeling，MCM）和交叉学科建模竞赛（Interdisciplinary Contest in Modeling，ICM）。目前的练习围绕 2025 年 MCM C 题展开，使用历届夏季奥运会数据分析奖牌分布，并以 2028 年奥运会奖牌预测为建模练习。

## 题目与数据

- 2025 年 MCM C 题题面与仓库中的分析文档。[题目 PDF](2025_MCM_Problem_C.pdf) · [分析文档](2025MCM-C%E9%A2%98%E5%88%86%E6%9E%90.docx)
- 随题数据包含运动员、主办地、奖牌榜和比赛项目等 CSV 文件。[数据目录](2025_Problem_C_Data/) · [数据字典](2025_Problem_C_Data/data_dictionary.csv)

## 分析代码

- Python 数据探索脚本按奥运届次和代表团汇总 1992–2024 年的数据，并绘制 2024 年巴黎奥运会奖牌分布图。[数据探索脚本](analysis/explore_olympic_data.py)
- Python 奖牌模型包含历史回测、2028 年奖牌预测、首次获牌概率估计和情景分析。[奖牌建模脚本](analysis/olympic_model.py)
- Python 导出脚本整理各运动项目的历史数据、项目设置和代表团首次获牌年份。[数据导出脚本](analysis/matlab/export_sport_inputs.py)
- MATLAB 脚本读取数据探索生成的代表团汇总表，比较不同历史窗口的奖牌预测基线，并生成 2028 年的基线预测。[MATLAB 基线脚本](analysis/matlab/medal_baseline.m)

## 已保存的输出

- 代表团汇总表、各运动项目的历史数据和巴黎奥运会奖牌分布图。[数据分析输出](output/data_analysis/)
- 2028 年奖牌榜预测、首次获牌概率、分项目预测和情景预测等 CSV 与 JSON 文件。[模型输出](output/model/)
- 历史窗口回测结果和 2028 年基线预测表。[MATLAB 输出](output/matlab/)
