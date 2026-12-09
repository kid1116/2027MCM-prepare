# 2027 MCM/ICM 备赛工作区

本仓库记录团队 130 的数学建模备赛过程，涵盖数据清洗、MATLAB 基线实验、Python 分项目建模、历史回测和英文论文写作。本次练习选做 [2025 年 MCM C 题](2025_MCM_Problem_C.pdf)。

## 项目成果

- [最终论文 PDF](2025_MCM_C_Team_130.pdf)（17 页英文解答和 1 页 AI 使用报告）及 [LaTeX 源文件](paper/main.tex)。
- [2028 年奖牌预测表](output/model/medal_table_2028.csv)收录 204 个代表团的金牌和总奖牌预测及 90% 预测区间。
- [模型结果](output/model/)包括分项目预测、首牌概率、回测和情景分析。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`2025_Problem_C_Data/`](2025_Problem_C_Data/) | 原始数据与[数据字典](2025_Problem_C_Data/data_dictionary.csv) |
| [`analysis/`](analysis/) | Python 数据探索、分项目模型、模型验证与论文表格生成 |
| [`MATLAB_analysis.m`](MATLAB_analysis.m) | 基线实验，从上届成绩逐步加入近三届加权、主场修正与奖牌池约束 |
| [`output/`](output/) | [数据分析](output/data_analysis/)、[MATLAB 基线](output/matlab/)及[模型结果](output/model/) |
| [`paper/`](paper/) | LaTeX 源文件与生成的论文表格 |

## 复现

从仓库根目录运行以下命令。Python 脚本依赖 NumPy、pandas、Pillow 和 ReportLab，论文编译需要 TeX Live 和 `latexmk`。

```powershell
python analysis/explore_olympic_data.py
python analysis/olympic_model.py
python analysis/validate_medal_model.py --parameters
python analysis/build_paper_tables.py
cd paper
latexmk -pdf main.tex
```

复现 MATLAB 基线时，在生成数据分析输出后，从仓库根目录在 MATLAB 中运行以下命令。

```matlab
T = readtable("output/data_analysis/delegation_edition_1992_2024.csv", ...
    "TextType", "string");
MATLAB_analysis
```
