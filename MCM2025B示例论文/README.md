# MCM 竞赛论文模板
由团队2506454完成，供东南大学的同学用于MCM竞赛参考模板。

*注：该模板只包含摘要及正文部分，若竞赛需要Memo、AI使用说明等，需自行添加相应内容。*

## 文件结构

```
MCM_template/
├── main.tex              # LaTeX 主文件
├── references.bib        # 参考文献文件
├── figure/              # 图片目录
└── main.pdf             # 编译输出文件（生成）
```

## 编译说明

### 方法 1：使用 pdflatex（推荐完整编译）

为了正确编译包含参考文献和交叉引用的文档，请按顺序运行以下命令：

```bash
cd /MCM_template

# 第一次编译 - 生成辅助文件
pdflatex main.tex

# 处理参考文献
bibtex main

# 第二次编译 - 插入引用
pdflatex main.tex

# 第三次编译 - 更新交叉引用
pdflatex main.tex
```

### 方法 2：使用 latexmk（自动化）

最简单的方法 - 自动处理所有编译步骤：

```bash
cd /MCM_template
latexmk -pdf main.tex
```

清理辅助文件：
```bash
latexmk -c
```

### 方法 3：快速编译（不更新参考文献）

用于快速预览，当你没有修改引用时：

```bash
cd /MCM_template
pdflatex main.tex
```
