# 中文领域特定问答系统 (Domain-Specific QA System)

基于大语言模型和RAG（检索增强生成）技术的中文领域特定问答系统。本项目以医疗领域为例，支持长上下文、多轮对话、引用来源显示和不确定性检测。

## 功能特点

- ✅ **数据准备**：支持数据收集、清洗、分块和向量数据库构建
- ✅ **RAG架构**：检索增强生成，结合向量检索和大语言模型
- ✅ **多轮对话**：支持上下文记忆的多轮对话
- ✅ **长上下文**：支持超过32k tokens的长上下文处理
- ✅ **引用来源**：自动提取和显示答案来源
- ✅ **不确定性检测**：能够识别并拒绝不确定的回答
- ✅ **模型微调**：支持LoRA微调提升领域准确率
- ✅ **评估系统**：支持准确率、F1、ROUGE、幻觉率等指标
- ✅ **Web界面**：支持Gradio、Streamlit、FastAPI三种Web部署方式
- ✅ **迭代优化**：支持更新embedding模型、检索策略、prompt和微调数据

## 项目结构

```
.
├── config.yaml              # 配置文件
├── requirements.txt         # 依赖包
├── prepare_data.py          # 数据准备脚本
├── main.py                  # 主程序入口
├── evaluate.py              # 评估脚本
├── data/                    # 数据目录
│   ├── raw/                 # 原始数据
│   ├── processed/           # 处理后的数据
│   ├── vector_db/           # 向量数据库
│   └── test/                # 测试数据
├── models/                  # 模型目录
│   └── finetuned/           # 微调后的模型
├── logs/                    # 日志目录
└── src/                     # 源代码
    ├── data_preparation/    # 数据准备模块
    ├── vector_db/           # 向量数据库模块
    ├── rag/                 # RAG核心模块
    ├── finetune/            # 模型微调模块
    ├── evaluation/          # 评估模块
    └── web/                 # Web界面模块
```

## 安装步骤

### 1. 环境要求

- Python 3.8+
- CUDA 11.8+ (如果使用GPU)
- 至少16GB内存（推荐32GB+）
- 至少20GB磁盘空间（用于模型和向量数据库）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置

编辑 `config.yaml` 文件，根据你的需求修改配置：

- **领域设置**：选择领域（医疗/法律/金融/教育）
- **模型配置**：选择LLM和Embedding模型
- **RAG配置**：调整检索和生成参数
- **Web配置**：设置端口和分享选项

## 使用指南

### 1. 数据准备

首先需要准备领域数据（至少5k条QA对或文档）：

```bash
python prepare_data.py --config config.yaml --num_samples 5000
```

这个脚本会：
1. 收集数据（从CMedQA或其他来源）
2. 清洗数据（去重、过滤）
3. 文本分块
4. 构建向量数据库

### 2. 启动Web界面

**方式1：Gradio（推荐）**
```bash
python main.py --config config.yaml --mode web
```
然后在浏览器中打开 `http://localhost:7860`

**方式2：Streamlit**
```bash
streamlit run run_streamlit.py
```
或者：
```bash
python main.py --config config.yaml --mode streamlit
```

**方式3：FastAPI**
```bash
python main.py --config config.yaml --mode fastapi
```
然后在浏览器中打开 `http://localhost:8000`

### 3. 命令行交互

```bash
python main.py --config config.yaml --mode cli
```

### 4. 模型评估

```bash
python evaluate.py --config config.yaml --test_data data/test/test_set.json --output results.json
```

### 5. 模型微调（可选）

如果需要微调模型以提升领域准确率：

```bash
python train_finetune.py \
    --config config.yaml \
    --train_data data/train/train_data.json \
    --output_dir models/finetuned \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 2e-4
```

详细说明请参考 `QUICK_START.md`

## 配置说明

### 模型选择

**LLM模型（生成）：**
- `Qwen/Qwen2.5-7B-Instruct` - 推荐，中文支持好
- `meta-llama/Llama-3.1-8B-Instruct` - 需要申请访问
- `google/gemma-2-9b-it` - 需要申请访问

**Embedding模型（检索）：**
- `BAAI/bge-large-zh-v1.5` - 推荐，中文embedding
- `BAAI/bge-base-zh-v1.5` - 更小更快

### RAG参数调优

- `chunk_size`: 文档分块大小（推荐512-1024）
- `chunk_overlap`: 块重叠大小（推荐50-100）
- `top_k`: 检索文档数量（推荐3-10）
- `similarity_threshold`: 相似度阈值（推荐0.6-0.8）

## 评估指标

系统支持以下评估指标：

- **准确率 (Accuracy)**: 基于语义相似度的准确率
- **F1分数**: Token级别的F1分数
- **ROUGE**: ROUGE-1, ROUGE-2, ROUGE-L分数
- **幻觉率 (Hallucination Rate)**: 检测模型生成不准确信息的比例
- **引用F1 (Citation F1)**: 引用来源的准确性（**必测指标**）

所有指标都会在评估报告中显示，并支持与基线版本对比。

## 性能优化建议

1. **使用GPU加速**：确保CUDA可用，使用GPU进行推理
2. **模型量化**：使用8bit或4bit量化减少显存占用
3. **批处理**：在数据准备时使用批处理生成embeddings
4. **缓存**：对常见问题使用缓存机制
5. **检索优化**：调整检索策略（dense/sparse/hybrid）

## 常见问题

### Q: 如何更换领域？

A: 修改 `config.yaml` 中的 `domain.name`，并准备对应领域的数据集。

### Q: 如何提升回答质量？

A: 
1. 增加训练数据量
2. 使用LoRA微调模型
3. 优化检索策略（调整top_k、相似度阈值）
4. 改进prompt工程

### Q: 显存不足怎么办？

A:
1. 使用更小的模型
2. 启用模型量化（8bit/4bit）
3. 减少batch_size
4. 使用CPU模式（较慢）

## 迭代优化

系统支持以下优化方式：

1. **更新Embedding模型**：修改 `config.yaml` 中的 `model.embedding_name`
2. **更新检索策略**：修改 `config.yaml` 中的 `rag.retrieval_strategy`（dense/sparse/hybrid）
3. **更新Prompt**：修改 `src/rag/generator.py` 中的 `_build_prompt` 方法
4. **更新微调数据**：准备新的训练数据，运行 `train_finetune.py`

## 文件命名规范

### 报告文件
- 实验报告：`学号-姓名-01-NLP.md` 或 `学号-姓名-01-NLP.pdf`
- 如有多个文件，可附加后缀，例如：`学号-姓名-01-NLP-附录.ipynb`

### Pull Request
- PR标题格式：`[作业01-NLP] 学号 姓名 - 领域特定RAG问答系统`
- PR描述必须填写 `.github/pull_request_template.md` 中的所有项

## 相关文档

- `QUICK_START.md` - 快速开始指南
- `实验报告模板.md` - 实验报告模板
- `.github/pull_request_template.md` - PR模板

## 许可证

本项目仅供学习和研究使用。

## 贡献

欢迎提交Issue和Pull Request！

## 联系方式

如有问题，请提交Issue。
