# 快速开始指南

## 一、环境准备

### 1. 安装Python依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量（如需要）

如果使用需要API密钥的模型，请设置环境变量：

```bash
export HF_TOKEN=your_huggingface_token  # 如果需要访问私有模型
```

## 二、数据准备

### 1. 收集数据（至少5k条）

```bash
python prepare_data.py --config config.yaml --num_samples 5000
```

这将：
- 收集/生成至少5000条领域QA对
- 清洗数据
- 进行文本分块
- 构建向量数据库

### 2. 验证数据

检查生成的数据文件：
- `data/raw/cmedqa_data.json` - 原始数据
- `data/processed/cleaned_data.json` - 清洗后的数据
- `data/processed/chunks.json` - 分块数据
- `data/vector_db/` - 向量数据库

## 三、启动系统

### 方式1：Gradio Web界面（推荐）

```bash
python main.py --config config.yaml --mode web
```

然后在浏览器打开 `http://localhost:7860`

### 方式2：Streamlit Web界面

```bash
streamlit run run_streamlit.py
```

或者：

```bash
python main.py --config config.yaml --mode streamlit
```

### 方式3：FastAPI Web服务

```bash
python main.py --config config.yaml --mode fastapi
```

然后在浏览器打开 `http://localhost:8000`

### 方式4：命令行交互

```bash
python main.py --config config.yaml --mode cli
```

## 四、模型微调（可选）

如果需要微调模型以提升领域准确率：

### 1. 准备训练数据

确保有格式化的训练数据（JSON格式，包含question和answer字段）

### 2. 运行微调

```bash
python train_finetune.py \
    --config config.yaml \
    --train_data data/train/train_data.json \
    --output_dir models/finetuned \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 2e-4
```

### 3. 使用微调后的模型

修改 `config.yaml` 中的模型路径：

```yaml
model:
  llm_name: "models/finetuned"  # 使用微调后的模型
```

## 五、评估系统

### 1. 准备测试数据

准备测试数据集（JSON格式），格式如下：

```json
[
  {
    "question": "测试问题",
    "answer": "参考答案",
    "sources": [{"source": "来源1"}]
  }
]
```

### 2. 运行评估

```bash
python evaluate.py \
    --config config.yaml \
    --test_data data/test/test_set.json \
    --output evaluation_results.json
```

### 3. 查看结果

评估结果将包含：
- **准确率 (Accuracy)**: 基于语义相似度的准确率
- **F1分数**: Token级别的F1分数
- **ROUGE**: ROUGE-1, ROUGE-2, ROUGE-L分数
- **幻觉率 (Hallucination Rate)**: 检测模型生成不准确信息的比例
- **引用F1 (Citation F1)**: 引用来源的准确性

## 六、常见问题

### Q1: 模型下载失败

**解决方案**：
1. 检查网络连接
2. 使用HuggingFace镜像或设置代理
3. 手动下载模型到本地

### Q2: 显存不足

**解决方案**：
1. 使用更小的模型
2. 启用模型量化（修改config.yaml）
3. 减少batch_size
4. 使用CPU模式（较慢）

### Q3: 向量数据库为空

**解决方案**：
1. 确保已运行数据准备脚本
2. 检查向量数据库路径配置
3. 重新构建向量数据库

### Q4: 检索结果不准确

**解决方案**：
1. 调整检索参数（top_k, similarity_threshold）
2. 尝试不同的检索策略（dense/hybrid）
3. 优化embedding模型
4. 改进数据质量

## 七、性能优化建议

1. **使用GPU加速**：确保CUDA可用
2. **模型量化**：使用8bit或4bit量化
3. **批处理**：在数据准备时使用批处理
4. **缓存机制**：对常见问题使用缓存
5. **检索优化**：调整检索策略和参数

## 八、下一步

- 查看 `README.md` 了解详细文档
- 查看 `实验报告模板.md` 了解如何撰写报告
- 查看 `.github/pull_request_template.md` 了解PR要求
