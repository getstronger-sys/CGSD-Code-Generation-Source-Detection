# LLM特性研究与分类工具

本项目是一个用于分析和分类不同大型语言模型(LLM)代码生成特性的工具集。

## 项目概述

该项目包含多种工具，用于比较和分析ChatGPT、Claude、DeepSeek、Gemini和Grok等不同LLM的代码输出特性，包括代码风格、变量使用频率、代码相似度等维度的分析。

## 主要功能

1. **代码风格分析** - 分析不同模型的代码风格特征
2. **变量频率分析** - 统计和可视化各模型的变量命名偏好
3. **代码相似度分析** - 计算和比较不同模型生成代码的相似性
4. **模型分类器** - 使用LLM2Vec等模型对代码响应进行分类

## 项目结构

- `classification.py` - LLM代码响应分类器实现
- `code_similarity_analyzer.py` - 代码相似度分析工具
- `code_style_analyzer.py` - 代码风格分析工具
- `variable_frequency_analyzer.py` - 变量频率分析工具
- `variable_frequency_visualizer.py` - 变量频率可视化工具
- `filtered_response/` - 过滤后的模型响应数据
- `response_json/` - 原始模型响应数据
- `visualizations/` - 分析结果可视化图表
- `top_10_variables/` - 各模型前10高频变量可视化结果

## 安装依赖

```bash
# 使用conda安装环境
source activate your_env_name
pip install -r requirements.txt
# 或使用environment.yml
conda env create -f environment.yml
```

## 使用说明

### 1. 运行分类器

```bash
python classification.py --classifier llm2vec --epochs 5 --output_dir ./output
```

### 2. 分析变量频率

```bash
python variable_frequency_analyzer.py
python variable_frequency_visualizer.py
```

### 3. 分析代码风格

```bash
python code_style_analyzer.py
```

## 注意事项

- 本项目需要较大的计算资源，特别是在运行LLM2Vec分类器时
- 部分功能需要预先下载模型文件
- 建议在GPU环境下运行以获得更好的性能

## 许可证

[MIT License](LICENSE)