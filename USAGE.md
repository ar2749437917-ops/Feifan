# 使用指南

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 确保有足够的磁盘空间（至少20GB用于模型）
# 如果使用GPU，确保CUDA已正确安装
```

### 2. 配置系统

编辑 `config.yaml`，主要配置项：

- **模型选择**：根据你的硬件选择模型
  - GPU显存 < 8GB: 使用较小的模型或启用量化
  - GPU显存 8-16GB: `Qwen2.5-7B-Instruct`
  - GPU显存 > 16GB: 可以使用更大的模型

- **设备设置**：`llm_device` 和 `embedding_device`
  - 有GPU: `cuda`
  - 无GPU: `cpu`（会较慢）

### 3. 数据准备

#### 方式一：使用示例数据（快速测试）

```bash
# 使用内置的示例数据快速测试
python quick_start.py --mode test
```

#### 方式二：准备完整数据集

```bash
# 准备至少5000条数据
python prepare_data.py --config config.yaml --num_samples 5000
```

**数据格式要求**：

JSON格式，每个条目包含：
```json
{
  "question": "问题文本",
  "answer": "答案文本",
  "source": "来源（可选）",
  "id": "唯一ID（可选）"
}
```

### 4. 启动系统

#### Web界面（推荐）

```bash
python main.py --config config.yaml --mode web
```

或使用快速启动：

```bash
python quick_start.py --mode web
```

访问 `http://localhost:7860` 使用Web界面。

#### 命令行界面

```bash
python main.py --config config.yaml --mode cli
```

## 高级功能

### 模型微调

如果需要提升特定领域的准确率，可以使用LoRA微调：

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.finetune.lora_finetune import LoRAFinetuner
import json

# 1. 加载模型
model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# 2. 准备训练数据
with open("data/processed/cleaned_data.json", 'r', encoding='utf-8') as f:
    train_data = json.load(f)

# 3. 初始化微调器
finetuner = LoRAFinetuner(model, tokenizer)
finetuner.prepare_model()

# 4. 准备数据集
dataset = finetuner.prepare_dataset(train_data)

# 5. 训练
finetuner.train(
    train_dataset=dataset,
    output_dir="models/finetuned",
    num_epochs=3,
    batch_size=4,
    learning_rate=2e-4
)
```

### 评估系统

准备测试数据集（格式与训练数据相同），然后运行：

```bash
python evaluate.py \
    --config config.yaml \
    --test_data data/test/test_set.json \
    --output evaluation_results.json
```

评估结果会包含：
- 准确率
- F1分数
- ROUGE分数
- 幻觉率
- 引用F1

### 优化建议

#### 1. 提升检索质量

- 调整 `top_k`：增加检索文档数量（但会增加上下文长度）
- 调整 `similarity_threshold`：降低阈值可检索更多文档
- 使用混合检索：`retrieval_strategy: "hybrid"`

#### 2. 提升生成质量

- 优化prompt：修改 `src/rag/generator.py` 中的 `_build_prompt` 方法
- 调整温度参数：降低 `temperature` 使回答更确定
- 增加上下文长度：调整 `max_context_length`

#### 3. 性能优化

- **使用量化**：在 `src/rag/generator.py` 中添加量化代码
  ```python
  from transformers import BitsAndBytesConfig
  
  quantization_config = BitsAndBytesConfig(
      load_in_8bit=True,
      llm_int8_threshold=6.0
  )
  ```

- **批处理**：在数据准备时使用批处理生成embeddings

- **缓存**：对常见问题实现缓存机制

## 常见问题排查

### 问题1：模型下载失败

**解决方案**：
- 使用HuggingFace镜像：设置环境变量
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```
- 手动下载模型到本地，修改配置中的模型路径

### 问题2：显存不足（CUDA out of memory）

**解决方案**：
1. 使用更小的模型
2. 启用8bit量化
3. 减少 `max_context_length`
4. 使用CPU模式（较慢）

### 问题3：检索结果为空

**可能原因**：
- 向量数据库未正确构建
- 相似度阈值过高
- 查询与文档不匹配

**解决方案**：
1. 检查向量数据库是否已构建：查看 `data/vector_db/` 目录
2. 降低 `similarity_threshold`
3. 增加 `top_k` 值
4. 检查数据质量

### 问题4：回答质量不佳

**解决方案**：
1. 增加训练数据量
2. 优化数据质量（清洗、去重）
3. 使用模型微调
4. 调整prompt模板
5. 增加检索的文档数量

### 问题5：中文支持问题

**解决方案**：
- 确保使用中文embedding模型：`BAAI/bge-large-zh-v1.5`
- 使用支持中文的LLM：`Qwen/Qwen2.5-7B-Instruct`
- 检查tokenizer是否正确处理中文

## 性能基准

在标准配置下的预期性能：

- **数据准备**：5000条数据约需10-30分钟（取决于硬件）
- **向量数据库构建**：约需5-15分钟
- **单次查询**：
  - GPU: 2-5秒
  - CPU: 10-30秒
- **Web界面响应**：3-8秒（包含检索和生成）

## 扩展功能

### 添加新领域

1. 修改 `config.yaml` 中的 `domain.name`
2. 准备对应领域的数据集
3. 可选：使用领域数据微调模型
4. 调整prompt模板以适应新领域

### 集成其他模型

在 `src/rag/generator.py` 中修改模型加载逻辑，支持其他开源LLM。

### 添加重排序

在 `src/rag/retriever.py` 中实现重排序逻辑，使用如 `BAAI/bge-reranker-large` 模型。

## 技术支持

如遇到问题，请：
1. 查看日志文件：`logs/`
2. 检查配置文件是否正确
3. 确认依赖包版本兼容
4. 提交Issue并附上错误信息
