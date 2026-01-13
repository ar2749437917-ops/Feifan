"""模型微调训练脚本"""
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.finetune.lora_finetune import LoRAFinetuner
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="模型微调训练脚本")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--train_data", type=str, required=True, help="训练数据路径")
    parser.add_argument("--output_dir", type=str, default="models/finetuned", help="输出目录")
    parser.add_argument("--num_epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="批大小")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="学习率")
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    logger.info("开始模型微调训练...")
    
    # 检查是否启用微调
    if not config['model']['fine_tune']['enabled']:
        logger.warning("配置中微调未启用，继续执行...")
    
    # 加载训练数据
    logger.info(f"加载训练数据: {args.train_data}")
    with open(args.train_data, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    
    logger.info(f"训练数据量: {len(train_data)}")
    
    # 加载模型和tokenizer
    model_name = config['model']['llm_name']
    logger.info(f"加载模型: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )
    
    # 初始化LoRA微调器
    lora_config = config['model']['fine_tune']
    finetuner = LoRAFinetuner(
        model=model,
        tokenizer=tokenizer,
        lora_r=lora_config.get('lora_r', 16),
        lora_alpha=lora_config.get('lora_alpha', 32),
        lora_dropout=lora_config.get('lora_dropout', 0.1)
    )
    
    # 准备模型（应用LoRA）
    logger.info("准备LoRA模型...")
    finetuner.prepare_model()
    
    # 准备数据集
    logger.info("准备训练数据集...")
    train_dataset = finetuner.prepare_dataset(
        train_data,
        max_length=config['model']['llm_max_length']
    )
    
    # 训练
    logger.info("开始训练...")
    finetuner.train(
        train_dataset=train_dataset,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    logger.info("训练完成！")
    logger.info(f"模型已保存至: {args.output_dir}")


if __name__ == "__main__":
    main()
