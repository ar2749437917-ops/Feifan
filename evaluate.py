"""评估脚本"""
import json
import argparse
from pathlib import Path
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from main import build_rag_system
from src.evaluation.evaluator import Evaluator

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="评估脚本")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--test_data", type=str, required=True, help="测试数据路径")
    parser.add_argument("--output", type=str, default="evaluation_results.json", help="输出文件路径")
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 构建RAG系统
    logger.info("构建RAG系统...")
    rag_system = build_rag_system(config)
    
    # 加载测试数据
    logger.info(f"加载测试数据: {args.test_data}")
    with open(args.test_data, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # 生成预测
    logger.info("生成预测...")
    predictions = []
    references = []
    
    for item in test_data:
        question = item.get('question', '')
        reference_answer = item.get('answer', '')
        reference_sources = item.get('sources', [])
        
        if not question:
            continue
        
        # 使用RAG系统生成回答
        result = rag_system.query(question, use_history=False)
        
        predictions.append({
            "answer": result['answer'],
            "sources": result['sources']
        })
        
        references.append({
            "answer": reference_answer,
            "sources": reference_sources
        })
    
    # 评估
    logger.info("进行评估...")
    evaluator = Evaluator()
    # 确保包含所有要求的指标
    required_metrics = ["accuracy", "f1", "rouge", "hallucination_rate", "citation_f1"]
    metrics = list(set(config['evaluation'].get('metrics', []) + required_metrics))
    results = evaluator.evaluate(predictions, references, metrics=metrics)
    
    # 保存结果
    logger.info(f"保存评估结果: {args.output}")
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 打印结果
    print("\n=== 评估结果 ===")
    for metric, value in results.items():
        if isinstance(value, dict):
            print(f"\n{metric}:")
            for k, v in value.items():
                print(f"  {k}: {v:.4f}")
        else:
            print(f"{metric}: {value:.4f}")
    
    logger.info("评估完成！")


if __name__ == "__main__":
    main()
