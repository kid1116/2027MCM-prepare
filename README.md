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
- 仓库根目录的练习脚本使用工作区中的 `T`，逐步比较上届基准、近三届加权、主场修正和奖牌池分配。[MATLAB 练习脚本](MATLAB_analysis.m)

## MATLAB 练习进度

已整理 1992–2024 年 9 届夏季奥运会的 1,783 条代表团—届次记录。在 MATLAB 中将当前文件夹切到仓库根目录，读入[代表团汇总表](output/data_analysis/delegation_edition_1992_2024.csv)后即可运行练习脚本。

```matlab
T = readtable("output/data_analysis/delegation_edition_1992_2024.csv", ...
    "TextType", "string");
MATLAB_analysis
```

| 版本 | 方法 | 回测结果 |
| --- | --- | --- |
| V0 | 以上届成绩预测下届 | 里约、东京、巴黎三届的平均绝对误差为 0.638 枚金牌、1.420 枚总奖牌。 |
| V1 | 近三届按由近及远的权重 `1`、`0.65`、`0.65^2` 加权 | 三届总奖牌平均绝对误差降到 1.373 枚，金牌误差基本持平。 |
| V2 | 用更早的主办案例估计东道主总奖牌修正系数 | 完整修正让东道主的预测更接近实际。减半后误差更高，目前保留完整修正。 |
| V3 | 估计全场总奖牌池，再按各代表团的实力份额分配 | 独立复算显示里约和巴黎低于 V2，东京略高。三届平均总奖牌 MAE 从 1.313 降至 1.307。 |

已在 MATLAB 读入赛程表并核对巴黎的 329 个小项，其中游泳有 35 个。若 2028 年沿用巴黎的小项总数，用近三届的奖牌与小项比率估计，全场总奖牌池约为 1,043 枚。

最终模型将 V3 的分配逻辑推广到各运动项目和奖牌颜色。游泳分项先验证接力奖牌去重和 35 个金牌名额的分配，随后用全部项目做联合模拟，得到 2028 年金牌和总奖牌预测区间及首牌概率。最终论文同时报告了逐届回测、赛程情景、教练案例和代表团的项目集中风险。

## 完整论文与复现

- 论文使用团队编号 130。[PDF](paper/main.pdf) · [LaTeX 入口](paper/main.tex)
- 主情景沿用巴黎的 329 个小项和 204 个常规代表团。预测区间和升降概率见[完整奖牌预测表](output/model/medal_table_2028.csv)。
- 从仓库根目录依次运行以下命令。分析需要 Python 的 NumPy、pandas 和 ReportLab，编译需要 TeX Live 与 `latexmk`。

```powershell
python analysis/olympic_model.py
python analysis/validate_medal_model.py --parameters
python analysis/build_paper_tables.py
cd paper
latexmk -pdf main.tex
```

## 已保存的输出

- 代表团汇总表、各运动项目的历史数据和巴黎奥运会奖牌分布图。[数据分析输出](output/data_analysis/)
- 2028 年奖牌榜预测、首次获牌概率、分项目预测和情景预测等 CSV 与 JSON 文件。[模型输出](output/model/)
- 历史窗口回测结果和 2028 年基线预测表。[MATLAB 输出](output/matlab/)
